// Unified audio & signaling transport for WebRTC (Opus + AEC3) and WebSocket (PCM).

export function waitIceGathering(peer, timeoutMs = 2000) {
  if (peer.iceGatheringState === "complete") return Promise.resolve();
  return new Promise((resolve) => {
    let done = false;
    const finish = () => {
      if (done) return;
      done = true;
      clearTimeout(t);
      peer.removeEventListener("icegatheringstatechange", onState);
      resolve();
    };
    const onState = () => {
      if (peer.iceGatheringState === "complete") finish();
    };
    const t = setTimeout(finish, timeoutMs);
    peer.addEventListener("icegatheringstatechange", onState);
  });
}

export async function fetchIceServers(qs) {
  try {
    const iceQs = new URLSearchParams();
    if (qs.get("token")) iceQs.set("token", qs.get("token"));
    const qstr = iceQs.toString();
    const resp = await fetch(`/rtc/ice` + (qstr ? `?${qstr}` : ""), { cache: "no-store" });
    if (!resp.ok) return [];
    const data = await resp.json();
    return Array.isArray(data.iceServers) ? data.iceServers : [];
  } catch {
    return [];
  }
}

export class CallTransport {
  constructor({ remoteAudioEl, onStatus, onMessage, onPlayoutProgress, onClosed }) {
    this.remoteAudioEl = remoteAudioEl;
    this.onStatus = onStatus;
    this.onMessage = onMessage;
    this.onPlayoutProgress = onPlayoutProgress;
    this.onClosed = onClosed;

    this.mode = "webrtc";
    this.ws = null;
    this.pc = null;
    this.dc = null;
    this.ctx = null;
    this.pctx = null;
    this.stream = null;
    this.node = null;
    this.player = null;
    this.micAnalyser = null;
    this.agentAnalyser = null;
    this.resample = (x) => x;

    this.rtcSessionId = "";
    this.iceRestartAttempts = 0;
    this.iceRestartInFlight = false;
    this.iceDisconnectTimer = 0;
    this.playoutAckTimer = 0;
    this.remoteVolRaf = 0;

    this.agentSpeakingSince = 0;
    this.agentPlayedMs = 0;
    this.currentGenId = 0;
  }

  sendControl(obj) {
    const raw = JSON.stringify(obj);
    if (this.dc && this.dc.readyState === "open") {
      try { this.dc.send(raw); } catch {}
      return true;
    }
    if (this.ws && this.ws.readyState === 1) {
      try { this.ws.send(raw); } catch {}
      return true;
    }
    return false;
  }

  rampRemoteVolume(target, durationMs) {
    if (this.remoteVolRaf) {
      cancelAnimationFrame(this.remoteVolRaf);
      this.remoteVolRaf = 0;
    }
    const audioEl = this.remoteAudioEl;
    if (!audioEl) return;
    const clamped = Math.max(0, Math.min(1, target));
    const startVol = audioEl.volume;
    if (!durationMs || durationMs <= 0 || Math.abs(clamped - startVol) < 0.005) {
      audioEl.volume = clamped;
      return;
    }
    const startTs = performance.now();
    const step = (now) => {
      const t = Math.min(1, (now - startTs) / durationMs);
      audioEl.volume = startVol + (clamped - startVol) * t;
      if (t < 1) {
        this.remoteVolRaf = requestAnimationFrame(step);
      } else {
        this.remoteVolRaf = 0;
      }
    };
    this.remoteVolRaf = requestAnimationFrame(step);
  }

  setOutputSampleRate(sampleRate) {
    if (this.mode !== "webrtc" && this.pctx && typeof sampleRate === "number" && sampleRate > 0) {
      this.resample = globalThis.PCM.makeResampler(sampleRate, this.pctx.sampleRate);
    }
  }

  setMicEnabled(enabled) {
    if (!this.stream) return;
    this.stream.getAudioTracks().forEach((track) => {
      track.enabled = Boolean(enabled);
    });
  }

  onAgentSpeakingStart(genId) {
    this.agentSpeakingSince = performance.now();
    this.agentPlayedMs = 0;
    if (typeof genId === "number" && genId > 0) {
      this.currentGenId = genId;
      if (this.player) {
        this.player.port.postMessage({ type: "set_gen", gen_id: genId });
      }
    }
    if (this.mode === "webrtc") {
      this.rampRemoteVolume(1.0, 0);
    }
  }

  onAgentSpeakingStop() {
    this.agentSpeakingSince = 0;
  }

  handlePlayoutControl(m) {
    if (this.mode === "webrtc") {
      if (m.action === "duck") {
        const g = typeof m.gain === "number" ? Math.max(0, Math.min(1, m.gain)) : 0.02;
        const rampMs = typeof m.ramp_ms === "number" && m.ramp_ms > 0 ? m.ramp_ms : 25;
        this.rampRemoteVolume(g, rampMs);
      } else if (m.action === "resume") {
        const rampMs = typeof m.ramp_ms === "number" && m.ramp_ms > 0 ? m.ramp_ms : 25;
        this.rampRemoteVolume(1.0, rampMs);
      } else if (m.action === "flush") {
        const fadeMs = typeof m.fade_out_ms === "number" && m.fade_out_ms > 0 ? m.fade_out_ms : 15;
        this.rampRemoteVolume(0, fadeMs);
        this.agentSpeakingSince = 0;
        this.sendControl({
          type: "playout_ack",
          gen_id: m.gen_id || this.currentGenId || 0,
          played_samples: Math.round(this.agentPlayedMs * 16),
          flushed: true,
        });
      }
      return;
    }
    if (this.player) {
      this.player.port.postMessage({
        type: m.action,
        gen_id: m.gen_id,
        gain: m.gain,
        ramp_ms: m.ramp_ms,
        fade_ms: m.fade_out_ms ?? m.fade_ms,
      });
    }
  }

  async start(mode, qs) {
    this.mode = mode;
    this.currentGenId = 0;
    this.agentSpeakingSince = 0;
    this.agentPlayedMs = 0;

    this.onStatus("Requesting mic…");
    const audioConstraints = {
      channelCount: 1,
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: true,
    };
    this.stream = await navigator.mediaDevices.getUserMedia({ audio: audioConstraints });
    const trackSettings = this.stream.getAudioTracks()[0]?.getSettings?.() || {};

    if (mode === "webrtc") {
      await this._startWebRTC(trackSettings, audioConstraints, qs);
    } else {
      await this._startWebSocket(trackSettings, audioConstraints, qs);
    }
  }

  async _attemptIceRestart(qs) {
    if (this.iceRestartInFlight) {
      return;
    }
    if (!this.pc || !this.rtcSessionId || this.iceRestartAttempts >= 2) {
      this.onClosed();
      return;
    }
    const pc = this.pc;
    const sessionId = this.rtcSessionId;
    this.iceRestartInFlight = true;
    this.iceRestartAttempts++;
    try {
      this.onStatus(`Reconnecting WebRTC (${this.iceRestartAttempts}/2)…`);
      const offer = await pc.createOffer({ iceRestart: true });
      if (this.pc !== pc) return;
      await pc.setLocalDescription(offer);
      await waitIceGathering(pc, 2500);
      if (this.pc !== pc) return;
      const rQs = new URLSearchParams();
      rQs.set("id", sessionId);
      if (qs.get("token")) rQs.set("token", qs.get("token"));
      const resp = await fetch(`/rtc/restart?${rQs.toString()}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          sdp: pc.localDescription.sdp,
          type: pc.localDescription.type,
        }),
      });
      if (this.pc !== pc) return;
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const ans = await resp.json();
      if (this.pc !== pc) return;
      await pc.setRemoteDescription({ type: ans.type || "answer", sdp: ans.sdp });
    } catch {
      if (this.pc === pc) {
        this.onClosed();
      }
    } finally {
      if (this.pc === pc) {
        this.iceRestartInFlight = false;
      }
    }
  }

  async _startWebRTC(trackSettings, audioConstraints, qs) {
    this.rtcSessionId = "";
    this.iceRestartAttempts = 0;
    this.iceRestartInFlight = false;
    clearTimeout(this.iceDisconnectTimer);
    this.iceDisconnectTimer = 0;

    this.ctx = new AudioContext({ latencyHint: "interactive" });
    const micSrc = this.ctx.createMediaStreamSource(this.stream);
    this.micAnalyser = this.ctx.createAnalyser();
    this.micAnalyser.fftSize = 256;
    this.micAnalyser.smoothingTimeConstant = 0.65;
    micSrc.connect(this.micAnalyser);

    const clientMeta = {
      type: "client_meta",
      mic_hz: trackSettings.sampleRate || this.ctx.sampleRate,
      play_hz: 16000,
      aec: trackSettings.echoCancellation ?? audioConstraints.echoCancellation,
      ns: trackSettings.noiseSuppression ?? audioConstraints.noiseSuppression,
      agc: trackSettings.autoGainControl ?? audioConstraints.autoGainControl,
      resampler: "webrtc-opus",
    };

    const iceServers = await fetchIceServers(qs);
    this.pc = new RTCPeerConnection(iceServers.length ? { iceServers } : {});
    // Keep mic muted during ICE/DTLS negotiation so startup clicks and pre-call
    // ambient noise are not sent to ASR before the call is ready.
    this.stream.getAudioTracks().forEach((track) => {
      track.enabled = false;
      this.pc.addTrack(track, this.stream);
    });

    this.dc = this.pc.createDataChannel("voxflow", { ordered: true });
    this.dc.onopen = () => {
      this.onStatus("Connecting…");
      this.sendControl(clientMeta);
    };
    this.dc.onmessage = (ev) => {
      if (typeof ev.data === "string") {
        this.onMessage(JSON.parse(ev.data));
      }
    };
    this.dc.onclose = () => this.onClosed();

    this.pc.ontrack = (ev) => {
      const remoteStream = (ev.streams && ev.streams[0]) ? ev.streams[0] : new MediaStream([ev.track]);
      if (this.remoteAudioEl) {
        this.remoteAudioEl.srcObject = remoteStream;
        this.remoteAudioEl.volume = 1.0;
        this.remoteAudioEl.play().catch(() => {});
      }
      // Passive visualizer tap only; never connect to ctx.destination so Chrome WebRTC AEC3 stays active.
      if (this.ctx) {
        try {
          const remoteSrc = this.ctx.createMediaStreamSource(remoteStream);
          this.agentAnalyser = this.ctx.createAnalyser();
          this.agentAnalyser.fftSize = 256;
          this.agentAnalyser.smoothingTimeConstant = 0.65;
          remoteSrc.connect(this.agentAnalyser);
        } catch {}
      }
    };

    this.pc.oniceconnectionstatechange = () => {
      if (!this.pc) return;
      const st = this.pc.iceConnectionState;
      if (st === "connected" || st === "completed") {
        clearTimeout(this.iceDisconnectTimer);
        this.iceDisconnectTimer = 0;
        if (this.iceRestartAttempts > 0) {
          this.onStatus("Live · WebRTC", "live");
        }
        this.iceRestartAttempts = 0;
      } else if (st === "failed") {
        clearTimeout(this.iceDisconnectTimer);
        this.iceDisconnectTimer = 0;
        this._attemptIceRestart(qs);
      } else if (st === "disconnected") {
        clearTimeout(this.iceDisconnectTimer);
        this.iceDisconnectTimer = setTimeout(() => {
          if (this.pc && (this.pc.iceConnectionState === "disconnected" || this.pc.iceConnectionState === "failed")) {
            this._attemptIceRestart(qs);
          }
        }, 3000);
      }
    };

    this.pc.onconnectionstatechange = () => {
      if (!this.pc) return;
      if (this.pc.connectionState === "closed") {
        this.onClosed();
      } else if (this.pc.connectionState === "failed") {
        this._attemptIceRestart(qs);
      }
    };

    this.onStatus("Negotiating WebRTC…");
    const offer = await this.pc.createOffer();
    await this.pc.setLocalDescription(offer);
    await waitIceGathering(this.pc, 2000);

    const qstr = qs.toString();
    const resp = await fetch(`/rtc/offer` + (qstr ? `?${qstr}` : ""), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        sdp: this.pc.localDescription.sdp,
        type: this.pc.localDescription.type,
      }),
    });
    if (!resp.ok) {
      const msg = (await resp.text()).trim() || `HTTP ${resp.status}`;
      throw new Error(msg);
    }
    const ans = await resp.json();
    this.rtcSessionId = ans.session_id || "";
    await this.pc.setRemoteDescription({ type: ans.type || "answer", sdp: ans.sdp });

    this.playoutAckTimer = setInterval(() => {
      if (!this.agentSpeakingSince) return;
      this.agentPlayedMs = Math.max(0, performance.now() - this.agentSpeakingSince);
      this.onPlayoutProgress(this.agentPlayedMs);
      this.sendControl({
        type: "playout_ack",
        gen_id: this.currentGenId || 0,
        played_samples: Math.round(this.agentPlayedMs * 16),
        flushed: false,
      });
    }, 200);
  }

  async _startWebSocket(trackSettings, audioConstraints, qs) {
    this.ctx = new AudioContext({ latencyHint: "interactive" });
    await this.ctx.audioWorklet.addModule("mic-worklet.js");

    try { this.pctx = new AudioContext({ latencyHint: "interactive", sampleRate: 16000 }); }
    catch { this.pctx = new AudioContext({ latencyHint: "interactive" }); }
    this.resample = globalThis.PCM.makeResampler(16000, this.pctx.sampleRate);
    await this.pctx.audioWorklet.addModule("player-worklet.js");

    this.player = new AudioWorkletNode(this.pctx, "player-processor", { numberOfOutputs: 1, outputChannelCount: [1] });
    this.player.port.onmessage = (ev) => {
      const msg = ev.data;
      if (msg && msg.type === "playout_ack") {
        if (this.agentSpeakingSince && typeof msg.played_samples === "number") {
          this.agentPlayedMs = msg.played_samples / 16;
          this.onPlayoutProgress(this.agentPlayedMs);
        }
        this.sendControl({
          type: "playout_ack",
          gen_id: msg.gen_id || 0,
          played_samples: msg.played_samples || 0,
          flushed: Boolean(msg.flushed),
        });
      }
    };
    this.agentAnalyser = this.pctx.createAnalyser();
    this.agentAnalyser.fftSize = 256;
    this.agentAnalyser.smoothingTimeConstant = 0.65;
    this.player.connect(this.agentAnalyser);
    this.agentAnalyser.connect(this.pctx.destination);
    await this.pctx.resume();

    const src = this.ctx.createMediaStreamSource(this.stream);
    this.micAnalyser = this.ctx.createAnalyser();
    this.micAnalyser.fftSize = 256;
    this.micAnalyser.smoothingTimeConstant = 0.65;
    this.node = new AudioWorkletNode(this.ctx, "mic-processor");
    src.connect(this.micAnalyser);
    src.connect(this.node);

    const clientMeta = {
      type: "client_meta",
      mic_hz: this.ctx.sampleRate,
      play_hz: this.pctx.sampleRate,
      aec: trackSettings.echoCancellation ?? audioConstraints.echoCancellation,
      ns: trackSettings.noiseSuppression ?? audioConstraints.noiseSuppression,
      agc: trackSettings.autoGainControl ?? audioConstraints.autoGainControl,
      resampler: this.ctx.sampleRate === 16000 ? "native-16k" : "fir-lpf-linear",
    };

    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    qs.set("in_hz", "16000");
    qs.set("out_hz", String(this.pctx.sampleRate));
    const qstr = qs.toString();
    this.ws = new WebSocket(`${proto}//${location.host}/ws` + (qstr ? `?${qstr}` : ""));
    this.ws.binaryType = "arraybuffer";

    this.ws.onopen = () => {
      this.onStatus("Connecting…");
      this.sendControl(clientMeta);
    };

    this.ws.onmessage = (ev) => {
      if (typeof ev.data !== "string") {
        this._playFrame(ev.data);
        return;
      }
      this.onMessage(JSON.parse(ev.data));
    };

    this.ws.onclose = () => this.onClosed();
    this.ws.onerror = () => this.onStatus("Connection error", "error");
    this.node.port.onmessage = (ev) => {
      if (this.ws && this.ws.readyState === 1 && this.ws.bufferedAmount < 256 * 1024) {
        this.ws.send(ev.data);
      }
    };
  }

  _playFrame(buf) {
    const f = this.resample(globalThis.PCM.int16ToFloat(new Int16Array(buf)));
    if (f.length && this.player) {
      this.player.port.postMessage(f, [f.buffer]);
      if (this.agentSpeakingSince) {
        this.agentPlayedMs += 20;
        this.onPlayoutProgress(this.agentPlayedMs);
      }
    }
  }

  close(sendHangup = false) {
    if (sendHangup) {
      this.sendControl({ type: "hangup" });
    }
    if (this.remoteVolRaf) {
      cancelAnimationFrame(this.remoteVolRaf);
      this.remoteVolRaf = 0;
    }
    clearInterval(this.playoutAckTimer);
    clearTimeout(this.iceDisconnectTimer);
    this.playoutAckTimer = 0;
    this.iceDisconnectTimer = 0;
    this.rtcSessionId = "";
    this.iceRestartAttempts = 0;
    this.iceRestartInFlight = false;
    this.agentSpeakingSince = 0;

    if (this.ws) {
      this.ws.onopen = this.ws.onmessage = this.ws.onclose = this.ws.onerror = null;
      try { this.ws.close(); } catch {}
    }
    if (this.dc) {
      this.dc.onopen = this.dc.onmessage = this.dc.onclose = null;
      try { this.dc.close(); } catch {}
    }
    if (this.pc) {
      this.pc.ontrack = this.pc.oniceconnectionstatechange = this.pc.onconnectionstatechange = null;
      try { this.pc.close(); } catch {}
    }
    if (this.remoteAudioEl) {
      try { this.remoteAudioEl.pause(); } catch {}
      this.remoteAudioEl.srcObject = null;
      this.remoteAudioEl.volume = 1.0;
    }
    if (this.node) {
      try { this.node.port.onmessage = null; } catch {}
      try { this.node.disconnect(); } catch {}
    }
    try { this.micAnalyser && this.micAnalyser.disconnect(); } catch {}
    try { this.stream && this.stream.getTracks().forEach((t) => t.stop()); } catch {}
    if (this.player) {
      try { this.player.port.onmessage = null; } catch {}
      try { this.player.disconnect(); } catch {}
    }
    try { this.agentAnalyser && this.agentAnalyser.disconnect(); } catch {}
    try { this.ctx && this.ctx.close(); } catch {}
    try { this.pctx && this.pctx.close(); } catch {}

    this.ws = this.dc = this.pc = this.node = this.stream = null;
    this.ctx = this.pctx = this.player = this.micAnalyser = this.agentAnalyser = null;
    this.resample = (x) => x;
  }
}
