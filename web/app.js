"use strict";

(() => {
  const $ = (id) => document.getElementById(id);
  const tokenParam = new URLSearchParams(location.search).get("token");
  if (tokenParam === null && location.hash === "#token") $("tokenWrap").hidden = false;

  // ---- Audio, WebRTC & WS handles ----
  let ws = null;
  let pc = null;
  let dc = null;
  let activeTransport = "webrtc";
  let ctx = null;
  let pctx = null;
  let stream = null;
  let node = null;
  let player = null;
  let micAnalyser = null;
  let agentAnalyser = null;
  let resample = (x) => x;

  // ---- Render loop & timers ----
  let rafId = 0;
  let timerId = 0;
  let playoutAckTimer = 0;
  let agentSpeakingSince = 0;
  let currentGenId = 0;
  let callStartedAt = 0;
  let callSeq = 0;

  // ---- Persistent Timeline Buffer (only cleared on browser page refresh) ----
  const SAMPLE_STEP_MS = 40; // 25 Hz envelope history (~1500 samples/min)
  const WINDOW_BARS = 96;    // ~3.84 s visible on canvas at once
  const waveHistory = [];    // { tMs, u, a, stage }
  const waveMarkers = [];    // { tMs, short, color, label }
  let timelineBaseMs = 0;    // offset so multiple calls in one tab append cleanly
  let followLive = true;     // auto-scroll waveform tail while live
  let viewEndIdx = 0;        // rightmost sample index rendered when scrubbing
  let lastSamplePerf = 0;

  // ---- Live session UI state ----
  const state = {
    live: false,
    stage: "idle", // idle | listening | speaking | evaluating | thinking | agent
    vadActive: false,
    speechEndedAt: 0,
    targetWindowMs: 500,
    caps: null,
    // Streaming ASR state for the active user turn
    asrFinals: [],
    asrInterim: "",
    liveUserBubble: null,
    lastCommittedUserBubble: null,
    // Streaming Agent reply state
    liveAgentBubble: null,
    agentStreamText: "",
    agentSpeaking: false,
    agentPlayedMs: 0,
    agentSpokenIdx: 0,
    lastTurnMeta: {
      turnKind: "neutral",
      digitMode: false,
      windowMs: null,
      eouProb: null,
      inferMs: null,
    },
    // Persistent hit counters & last matched snippet (retained after call end)
    hits: {
      vad: 0,
      hesitation: 0,
      terminal: 0,
      digit: 0,
      lastHesitationKey: "",
      lastTerminalKey: "",
      lastDigitKey: "",
    },
    eventCount: 0,
    traceCount: 0,
  };

  // ---- Waveform canvas setup ----
  const canvas = $("waveCanvas");
  const c2d = canvas.getContext("2d");
  const micTimeBuf = new Uint8Array(256);
  const agentTimeBuf = new Uint8Array(256);
  const scrubEl = $("waveScrub");

  function resizeCanvas() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    if (rect.width > 0 && rect.height > 0) {
      canvas.width = Math.round(rect.width * dpr);
      canvas.height = Math.round(rect.height * dpr);
      c2d.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
  }
  window.addEventListener("resize", resizeCanvas);
  resizeCanvas();

  function currentTimelineMs() {
    if (!callStartedAt) {
      return waveHistory.length ? waveHistory[waveHistory.length - 1].tMs : 0;
    }
    return timelineBaseMs + Math.max(0, performance.now() - callStartedAt);
  }

  function formatTimelineMs(ms) {
    const totalSec = Math.max(0, ms / 1000);
    const m = String(Math.floor(totalSec / 60)).padStart(2, "0");
    const s = (totalSec % 60).toFixed(1).padStart(4, "0");
    return `${m}:${s}`;
  }

  function syncScrubber() {
    const maxIdx = Math.max(0, waveHistory.length - 1);
    scrubEl.max = String(maxIdx);
    scrubEl.disabled = waveHistory.length === 0;
    if (followLive) {
      viewEndIdx = maxIdx;
      scrubEl.value = String(maxIdx);
    } else {
      viewEndIdx = Math.min(viewEndIdx, maxIdx);
      scrubEl.value = String(viewEndIdx);
    }
    const curMs = waveHistory.length ? waveHistory[viewEndIdx].tMs : 0;
    const totalMs = waveHistory.length ? waveHistory[maxIdx].tMs : 0;
    $("scrubTime").textContent = `${formatTimelineMs(curMs)} / ${formatTimelineMs(totalMs)}`;
  }

  scrubEl.addEventListener("input", () => {
    const idx = Number(scrubEl.value);
    const maxIdx = Math.max(0, waveHistory.length - 1);
    viewEndIdx = idx;
    followLive = state.live && idx >= maxIdx - 2;
    syncScrubber();
  });

  function jumpWaveformTo(tMs) {
    if (!waveHistory.length) return;
    // Find closest sample index and center it slightly to the right of middle.
    let best = waveHistory.length - 1;
    for (let i = 0; i < waveHistory.length; i++) {
      if (waveHistory[i].tMs >= tMs) {
        best = i;
        break;
      }
    }
    const maxIdx = waveHistory.length - 1;
    viewEndIdx = Math.min(maxIdx, Math.max(Math.min(WINDOW_BARS - 1, maxIdx), best + Math.floor(WINDOW_BARS * 0.25)));
    followLive = false;
    syncScrubber();
  }

  function recordMarker(short, color, label) {
    const tMs = currentTimelineMs();
    waveMarkers.push({ tMs, short, color, label });
    return tMs;
  }

  function sampleRMS(analyser, buf) {
    if (!analyser) return 0;
    analyser.getByteTimeDomainData(buf);
    let sum = 0;
    for (let i = 0; i < buf.length; i++) {
      const v = (buf[i] - 128) / 128;
      sum += v * v;
    }
    return Math.min(1, Math.sqrt(sum / buf.length) * 3.4);
  }

  function stageColor(stage) {
    switch (stage) {
      case "speaking": return "#10b981";
      case "evaluating": return "#f59e0b";
      case "barge_pending": return "#fb7185";
      case "thinking": return "#a78bfa";
      case "agent": return "#38bdf8";
      case "listening": return "#22d3ee";
      default: return "#475569";
    }
  }

  function drawWaveform(nowMs) {
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    if (w <= 0 || h <= 0) {
      rafId = requestAnimationFrame(drawWaveform);
      return;
    }

    if (state.live && nowMs - lastSamplePerf >= SAMPLE_STEP_MS) {
      lastSamplePerf = nowMs;
      const uRms = sampleRMS(micAnalyser, micTimeBuf);
      const aRms = sampleRMS(agentAnalyser, agentTimeBuf);
      waveHistory.push({
        tMs: currentTimelineMs(),
        u: state.stage === "agent" ? uRms * 0.25 : uRms,
        a: aRms,
        stage: state.stage,
      });
      syncScrubber();
    }

    // Update client-side silence countdown bar smoothly without touching server.
    if (state.live && state.stage === "evaluating" && state.speechEndedAt > 0) {
      const elapsed = Math.max(0, Math.round(performance.now() - state.speechEndedAt));
      const target = Math.max(1, Math.round(state.targetWindowMs || 500));
      const pct = Math.min(100, (elapsed / target) * 100);
      $("silenceBar").style.width = pct.toFixed(1) + "%";
      $("silenceBar").style.background = pct >= 90 ? "var(--amber)" : "var(--cyan)";
      $("silenceVal").textContent = `${elapsed} / ${target} ms`;
    }

    // Clear canvas
    c2d.clearRect(0, 0, w, h);

    const midY = h * 0.56;
    c2d.strokeStyle = "rgba(148, 163, 184, 0.16)";
    c2d.lineWidth = 1;
    c2d.beginPath();
    c2d.moveTo(0, midY);
    c2d.lineTo(w, midY);
    c2d.stroke();

    const padX = 10;
    const gap = 2;
    const barW = Math.max(2, (w - padX * 2 - (WINDOW_BARS - 1) * gap) / WINDOW_BARS);
    const maxAmp = h * 0.34;

    const endIdx = waveHistory.length ? Math.min(viewEndIdx, waveHistory.length - 1) : -1;
    const startIdx = endIdx - WINDOW_BARS + 1;

    // Draw mirrored waveform bars from persistent history (never wiped on hangup)
    for (let slot = 0; slot < WINDOW_BARS; slot++) {
      const idx = startIdx + slot;
      if (idx < 0 || idx >= waveHistory.length) continue;
      const s = waveHistory[idx];
      const x = padX + slot * (barW + gap);
      const uH = Math.max(2, s.u * maxAmp);
      const aH = s.a * maxAmp;

      c2d.fillStyle = stageColor(s.stage === "agent" ? "idle" : s.stage);
      c2d.globalAlpha = s.stage === "agent" ? 0.28 : 0.86;
      c2d.fillRect(x, midY - uH, barW, uH * 2);

      if (aH > 1.5) {
        c2d.fillStyle = "#a78bfa";
        c2d.globalAlpha = 0.88;
        c2d.fillRect(x, midY - aH, barW, aH * 2);
      }
    }
    c2d.globalAlpha = 1;

    // Draw event markers (VAD / Hesitation / Farewell / EOU / Commit / Hangup) inside visible window
    if (endIdx >= 0 && waveMarkers.length) {
      const firstValidIdx = Math.max(0, startIdx);
      const minT = waveHistory[firstValidIdx].tMs;
      const maxT = waveHistory[endIdx].tMs;
      let lastLabelX = -100;

      c2d.font = '600 10px ui-monospace, SFMono-Regular, Menlo, monospace';
      for (let i = 0; i < waveMarkers.length; i++) {
        const mk = waveMarkers[i];
        if (mk.tMs < minT || mk.tMs > maxT + SAMPLE_STEP_MS) continue;
        // Find nearest slot
        let slot = WINDOW_BARS - 1;
        for (let s = firstValidIdx; s <= endIdx; s++) {
          if (waveHistory[s].tMs >= mk.tMs) {
            slot = s - startIdx;
            break;
          }
        }
        const x = padX + slot * (barW + gap) + barW * 0.5;
        c2d.strokeStyle = mk.color;
        c2d.globalAlpha = 0.55;
        c2d.lineWidth = 1;
        c2d.beginPath();
        c2d.moveTo(x, 18);
        c2d.lineTo(x, h - 4);
        c2d.stroke();

        // Avoid overlapping top marker tags
        if (x - lastLabelX >= 36) {
          c2d.globalAlpha = 0.95;
          const tw = c2d.measureText(mk.short).width + 8;
          const bx = Math.max(4, Math.min(w - tw - 4, x - tw * 0.5));
          c2d.fillStyle = mk.color;
          c2d.fillRect(bx, 3, tw, 14);
          c2d.fillStyle = "#0b0f17";
          c2d.fillText(mk.short, bx + 4, 13);
          lastLabelX = bx + tw;
        }
      }
      c2d.globalAlpha = 1;
    }

    // Live oscilloscope overlay when actively in a call and following live tail
    if (state.live && followLive) {
      const activeAnalyser = state.stage === "agent" ? agentAnalyser : micAnalyser;
      const activeBuf = state.stage === "agent" ? agentTimeBuf : micTimeBuf;
      if (activeAnalyser) {
        activeAnalyser.getByteTimeDomainData(activeBuf);
        c2d.strokeStyle = state.stage === "agent" ? "rgba(196, 181, 253, 0.85)" : "rgba(226, 232, 240, 0.5)";
        c2d.lineWidth = 1.4;
        c2d.beginPath();
        const step = w / activeBuf.length;
        for (let i = 0; i < activeBuf.length; i++) {
          const y = midY + ((activeBuf[i] - 128) / 128) * (h * 0.28);
          if (i === 0) c2d.moveTo(0, y);
          else c2d.lineTo(i * step, y);
        }
        c2d.stroke();
      }
    }

    rafId = requestAnimationFrame(drawWaveform);
  }
  rafId = requestAnimationFrame(drawWaveform);

  // ---- UI helpers ----
  function setStatus(text, mode) {
    $("status").textContent = text;
    const dot = $("brandDot");
    dot.classList.remove("live", "error");
    if (mode === "live") dot.classList.add("live");
    else if (mode === "error") dot.classList.add("error");
  }

  function setStage(stage, markerText) {
    state.stage = stage;
    const badge = $("stageBadge");
    badge.dataset.stage = stage;
    const labels = {
      idle: "IDLE",
      listening: "LISTENING",
      speaking: "USER SPEAKING",
      evaluating: "EVALUATING EOU",
      barge_pending: "BARGE PENDING",
      thinking: "THINKING",
      agent: "AGENT SPEAKING",
    };
    badge.textContent = labels[stage] || stage.toUpperCase();
    if (markerText) $("waveMarker").textContent = markerText;
  }

  function setDetector(elId, textId, activeClass, text) {
    const el = $(elId);
    el.className = "detector" + (el.classList.contains("wide") ? " wide" : "") + (activeClass ? " " + activeClass : "");
    $(textId).textContent = text;
  }

  function updateCallTimer() {
    if (!callStartedAt) return;
    const sec = Math.floor((performance.now() - callStartedAt) / 1000);
    const m = String(Math.floor(sec / 60)).padStart(2, "0");
    const s = String(sec % 60).padStart(2, "0");
    $("callTimer").textContent = `${m}:${s}`;
  }

  function clearEmptyState() {
    const empty = $("emptyState");
    if (empty) empty.remove();
  }

  function scrollTranscript() {
    const p = $("transcript");
    p.scrollTop = p.scrollHeight;
  }

  // ---- Persistent Decision Trace Log ----
  function addTrace(badgeText, badgeCls, detailText, markerShort, markerColor) {
    const empty = $("traceEmpty");
    if (empty) empty.remove();

    const tMs = markerShort ? recordMarker(markerShort, markerColor, detailText) : currentTimelineMs();
    state.traceCount++;
    $("traceCount").textContent = String(state.traceCount);

    const item = document.createElement("button");
    item.type = "button";
    item.className = "trace-item";
    item.title = "点击定位到声波对应时间点";

    const ts = document.createElement("span");
    ts.className = "trace-ts";
    ts.textContent = formatTimelineMs(tMs);

    const tag = document.createElement("span");
    tag.className = "tag " + (badgeCls || "");
    tag.textContent = badgeText;

    const desc = document.createElement("span");
    desc.className = "trace-desc";
    desc.textContent = detailText;

    item.append(ts, tag, desc);
    item.onclick = () => jumpWaveformTo(tMs);

    const list = $("traceList");
    list.append(item);
    list.scrollTop = list.scrollHeight;
  }

  function addCallDivider(num) {
    clearEmptyState();
    const row = document.createElement("div");
    row.className = "call-divider";
    row.textContent = `Call #${num}`;
    $("transcript").append(row);
    scrollTranscript();

    const empty = $("traceEmpty");
    if (empty) empty.remove();
    const tDiv = document.createElement("div");
    tDiv.className = "trace-divider";
    tDiv.textContent = `── Call #${num} ──`;
    $("traceList").append(tDiv);
  }

  function applyPolicySignals(payload, snippet) {
    if (!payload) return;
    const kind = payload.turn_kind || "";
    const digit = Boolean(payload.digit_mode);
    const winMs = typeof payload.window_ms === "number" ? payload.window_ms : null;

    if (winMs !== null && winMs > 0) {
      state.targetWindowMs = winMs;
      state.lastTurnMeta.windowMs = winMs;
      $("windowSummary").textContent = `Window: ${Math.round(winMs)} ms`;
      if (state.stage !== "evaluating") {
        $("silenceVal").textContent = `0 / ${Math.round(winMs)} ms`;
      }
    }

    const preview = snippet ? `"${snippet.slice(0, 24)}"` : "";

    if (kind) {
      state.lastTurnMeta.turnKind = kind;
      if (kind === "hesitation") {
        const key = `${callSeq}:${snippet || ""}:${winMs || ""}`;
        if (state.hits.lastHesitationKey !== key) {
          state.hits.lastHesitationKey = key;
          state.hits.hesitation++;
          addTrace(
            "停顿词",
            "hesitation",
            `${preview || "Hesitation"} → ${winMs ? `延长至 ${Math.round(winMs)}ms` : "窗口延长"}`,
            "停顿",
            "#f59e0b"
          );
        }
        setDetector(
          "detHesitation",
          "detHesitationText",
          "active-amber",
          `×${state.hits.hesitation} · ${preview || "Matched"} ${winMs ? `(${Math.round(winMs)}ms)` : ""}`
        );
      } else if (kind === "terminal") {
        const key = `${callSeq}:${snippet || ""}:${winMs || ""}`;
        if (state.hits.lastTerminalKey !== key) {
          state.hits.lastTerminalKey = key;
          state.hits.terminal++;
          addTrace(
            "告别词",
            "terminal",
            `${preview || "Farewell"} → ${winMs ? `收紧至 ${Math.round(winMs)}ms` : "窗口收紧"}`,
            "告别",
            "#10b981"
          );
        }
        setDetector(
          "detTerminal",
          "detTerminalText",
          "active-emerald",
          `×${state.hits.terminal} · ${preview || "Matched"} ${winMs ? `(${Math.round(winMs)}ms)` : ""}`
        );
      }
    }

    state.lastTurnMeta.digitMode = digit;
    if (digit) {
      const key = `${callSeq}:${snippet || ""}`;
      if (state.hits.lastDigitKey !== key) {
        state.hits.lastDigitKey = key;
        state.hits.digit++;
        addTrace(
          "数字听写",
          "digit",
          `${preview || "Digit sequence"} → ${winMs ? `延长至 ${Math.round(winMs)}ms` : "窗口延长"}`,
          "数字",
          "#38bdf8"
        );
      }
      setDetector(
        "detDigit",
        "detDigitText",
        "active-sky",
        `×${state.hits.digit} · ${winMs ? `hold ${Math.round(winMs)}ms` : "Active"}`
      );
    }
  }

  // ---- Streaming User Transcript Rendering ----
  function setBubbleMeta(metaEl, roleText, tagText, tagClass, tagFirst) {
    metaEl.textContent = "";
    const role = document.createElement("span");
    role.className = "bubble-role";
    role.textContent = roleText;
    const tag = document.createElement("span");
    tag.className = tagClass;
    tag.textContent = tagText;
    if (tagFirst) {
      metaEl.append(tag, role);
    } else {
      metaEl.append(role, tag);
    }
  }

  function ensureLiveUserBubble() {
    clearEmptyState();
    if (state.liveUserBubble) return state.liveUserBubble;
    const row = document.createElement("div");
    row.className = "bubble-row user live";

    const meta = document.createElement("div");
    meta.className = "bubble-meta";
    setBubbleMeta(meta, "You", "LIVE ASR", "tag live-asr", true);

    const bubble = document.createElement("div");
    bubble.className = "bubble";

    row.append(meta, bubble);
    $("transcript").append(row);
    state.liveUserBubble = { row, meta, bubble };
    return state.liveUserBubble;
  }

  function renderLiveUserBubble() {
    const textFinal = state.asrFinals.join(" ").trim();
    const textInterim = state.asrInterim.trim();
    if (!textFinal && !textInterim) return;

    const b = ensureLiveUserBubble();
    b.bubble.textContent = "";
    if (textFinal) {
      const spanFinal = document.createElement("span");
      spanFinal.textContent = textFinal + (textInterim ? " " : "");
      b.bubble.append(spanFinal);
    }
    if (textInterim) {
      const spanInt = document.createElement("span");
      spanInt.className = "asr-interim";
      spanInt.textContent = textInterim;
      b.bubble.append(spanInt);
    }
    const cursor = document.createElement("span");
    cursor.className = "cursor";
    b.bubble.append(cursor);

    updateUserBubbleTags(b.meta, true, null);
    scrollTranscript();
  }

  function updateUserBubbleTags(metaEl, isLive, s1Ms) {
    metaEl.textContent = "";
    if (isLive) {
      const t = document.createElement("span");
      t.className = "tag live-asr";
      t.textContent = "LIVE ASR";
      metaEl.append(t);
    } else if (typeof s1Ms === "number") {
      const t = document.createElement("span");
      t.className = "tag";
      t.textContent = `S1 ${Math.round(s1Ms)}ms`;
      metaEl.append(t);
    }
    if (state.lastTurnMeta.turnKind === "hesitation") {
      const t = document.createElement("span");
      t.className = "tag hesitation";
      t.textContent = "停顿词";
      metaEl.append(t);
    } else if (state.lastTurnMeta.turnKind === "terminal") {
      const t = document.createElement("span");
      t.className = "tag terminal";
      t.textContent = "告别词";
      metaEl.append(t);
    }
    if (state.lastTurnMeta.digitMode) {
      const t = document.createElement("span");
      t.className = "tag digit";
      t.textContent = "数字听写";
      metaEl.append(t);
    }
    if (!isLive && typeof state.lastTurnMeta.eouProb === "number") {
      const t = document.createElement("span");
      t.className = "tag";
      t.textContent = `EOU ${Math.round(state.lastTurnMeta.eouProb * 100)}%`;
      metaEl.append(t);
    }
    const role = document.createElement("span");
    role.className = "bubble-role";
    role.textContent = "You";
    metaEl.append(role);
  }

  function commitUserBubble(text) {
    clearEmptyState();
    if (!state.liveUserBubble && state.lastCommittedUserBubble &&
        state.lastCommittedUserBubble.row.dataset.text &&
        text.startsWith(state.lastCommittedUserBubble.row.dataset.text)) {
      state.lastCommittedUserBubble.row.dataset.text = text;
      state.lastCommittedUserBubble.bubble.textContent = text;
      state.lastCommittedUserBubble.row.classList.remove("live");
      scrollTranscript();
      return;
    }

    const b = ensureLiveUserBubble();
    b.row.classList.remove("live");
    b.row.dataset.text = text;
    b.bubble.textContent = text;
    updateUserBubbleTags(b.meta, false, null);

    state.lastCommittedUserBubble = b;
    state.liveUserBubble = null;
    state.asrFinals = [];
    state.asrInterim = "";
    scrollTranscript();
  }

  function reopenUserBubbleForContinuation() {
    if (!state.lastCommittedUserBubble) return;
    const b = state.lastCommittedUserBubble;
    const prevText = b.row.dataset.text || b.bubble.textContent || "";
    b.row.classList.add("live");
    state.liveUserBubble = b;
    state.asrFinals = prevText ? [prevText] : [];
    state.asrInterim = "";
    renderLiveUserBubble();
  }

  // ---- Streaming Agent Reply Rendering ----
  function ensureLiveAgentBubble() {
    clearEmptyState();
    if (state.liveAgentBubble) return state.liveAgentBubble;
    const row = document.createElement("div");
    row.className = "bubble-row agent live";

    const meta = document.createElement("div");
    meta.className = "bubble-meta";
    setBubbleMeta(meta, "Agent", "THINKING", "tag agent-live", false);

    const bubble = document.createElement("div");
    bubble.className = "bubble";

    row.append(meta, bubble);
    $("transcript").append(row);
    state.liveAgentBubble = { row, meta, bubble };
    return state.liveAgentBubble;
  }

  function showLiveAgentStatus(statusText, badgeLabel) {
    const b = ensureLiveAgentBubble();
    setBubbleMeta(b.meta, "Agent", badgeLabel || "LIVE", "tag agent-live", false);
    // Only show placeholder status text before streamed LLM text starts arriving.
    if (!state.agentStreamText) {
      b.bubble.textContent = statusText;
    }
    scrollTranscript();
  }

  function computeSpokenCharIndex(text, playedMs) {
    if (!text || playedMs <= 0) return 0;
    const audibleMs = Math.max(0, playedMs - 90);
    let acc = 0;
    let idx = 0;
    for (const ch of text) {
      const code = ch.codePointAt(0) || 0;
      const isCJK = (code >= 0x4E00 && code <= 0x9FFF) || (code >= 0x3040 && code <= 0x30FF) || (code >= 0xAC00 && code <= 0xD7AF);
      const isPause = /[,.!?;:，。！？；：、]/.test(ch);
      const step = isPause ? 210 : isCJK ? 175 : 58;
      acc += step;
      if (acc > audibleMs) break;
      idx += ch.length;
    }
    return idx;
  }

  function renderAgentBubble() {
    if (!state.liveAgentBubble || !state.agentStreamText) return;
    const b = state.liveAgentBubble;
    const text = state.agentStreamText;
    const spokenIdx = state.agentSpeaking ? computeSpokenCharIndex(text, state.agentPlayedMs) : 0;
    state.agentSpokenIdx = spokenIdx;

    b.row.classList.toggle("speaking", state.agentSpeaking);
    setBubbleMeta(b.meta, "Agent", state.agentSpeaking ? "SPEAKING" : "GENERATING", "tag agent-live", false);

    b.bubble.textContent = "";
    if (spokenIdx > 0) {
      const spoken = document.createElement("span");
      spoken.className = "agent-spoken";
      spoken.textContent = text.slice(0, spokenIdx);
      b.bubble.append(spoken);
    }
    if (spokenIdx < text.length) {
      const unspoken = document.createElement("span");
      unspoken.className = "agent-unspoken";
      unspoken.textContent = text.slice(spokenIdx);
      b.bubble.append(unspoken);
    }
    const cursor = document.createElement("span");
    cursor.className = "cursor agent-cursor";
    b.bubble.append(cursor);
  }

  function appendAgentDelta(delta) {
    if (!delta) return;
    state.agentStreamText += delta;
    ensureLiveAgentBubble();
    renderAgentBubble();
    scrollTranscript();
  }

  function removeLiveAgentStatus() {
    state.agentStreamText = "";
    state.agentSpeaking = false;
    state.agentPlayedMs = 0;
    state.agentSpokenIdx = 0;
    if (state.liveAgentBubble) {
      state.liveAgentBubble.row.remove();
      state.liveAgentBubble = null;
    }
  }

  function finalizeAgentMessage(text, extraTag) {
    clearEmptyState();
    const b = ensureLiveAgentBubble();
    b.row.classList.remove("live", "speaking");
    b.meta.textContent = "";
    const role = document.createElement("span");
    role.className = "bubble-role";
    role.textContent = "Agent";
    b.meta.append(role);
    if (extraTag) {
      const t = document.createElement("span");
      t.className = "tag " + (extraTag.cls || "");
      t.textContent = extraTag.label;
      b.meta.append(t);
    }
    b.bubble.textContent = text;
    state.liveAgentBubble = null;
    state.agentStreamText = "";
    state.agentSpeaking = false;
    state.agentPlayedMs = 0;
    state.agentSpokenIdx = 0;
    scrollTranscript();
  }

  function addSystemNotice(text) {
    clearEmptyState();
    const row = document.createElement("div");
    row.className = "bubble-row system";
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.textContent = text;
    row.append(bubble);
    $("transcript").append(row);
    scrollTranscript();
  }

  // ---- Telemetry Event Handler ----
  let lastAgentE2EMs = null;
  let pendingEndCall = false;

  function appendRawEvent(e) {
    state.eventCount++;
    $("eventCount").textContent = String(state.eventCount);
    const d = document.createElement("div");
    d.className = "ev";
    if (e.type === "InferenceDegraded") {
      const comp = e.payload && e.payload.component;
      d.classList.add(comp === "turn_predictor" || comp === "backchannel_classifier" ? "warn" : "err");
    } else if (e.type === "TTSCancelled" || e.type === "UserSilenceTimeout") d.classList.add("warn");
    const ms = e.ts_samples !== undefined ? (e.ts_samples / 16).toFixed(0) : "?";
    let extra = "";
    if (e.payload) {
      if (e.payload.text) extra = ` "${e.payload.text}"`;
      else if (typeof e.payload.eou_prob === "number") extra = ` p=${(e.payload.eou_prob * 100).toFixed(1)}%`;
      else if (e.payload.reason) extra = ` (${e.payload.reason})`;
    }
    d.textContent = `${ms}ms ${e.type || "event"}${extra}`;
    d.title = JSON.stringify(e);
    const p = $("events");
    p.append(d);
    while (p.childElementCount > 400) p.firstChild.remove();
    p.scrollTop = p.scrollHeight;
  }

  function handleTelemetryEvent(e) {
    appendRawEvent(e);
    const p = e.payload || {};

    switch (e.type) {
      case "VADSpeechStart":
        state.vadActive = true;
        state.speechEndedAt = 0;
        state.hits.vad++;
        $("silenceBar").style.width = "0%";
        $("silenceVal").textContent = `Speaking · target ${Math.round(state.targetWindowMs || 500)} ms`;
        setStage("speaking", "VAD Speech Start");
        setDetector("detVad", "detVadText", "active-emerald", `Speaking (×${state.hits.vad})`);
        addTrace("VAD 开始", "terminal", "检测到人声开始", "VAD+", "#10b981");
        break;

      case "VADSpeechEnd":
        state.vadActive = false;
        state.speechEndedAt = performance.now();
        setStage("evaluating", "VAD Speech End · Evaluating EOU");
        setDetector("detVad", "detVadText", "active-amber", `Silence · Waiting EOU (×${state.hits.vad})`);
        addTrace("VAD 结束", "hesitation", `人声暂停，等待窗口 ${Math.round(state.targetWindowMs || 500)}ms`, "VAD-", "#f59e0b");
        break;

      case "ASRPartial":
        if (typeof p.text === "string" && p.text.trim()) {
          state.asrInterim = p.text;
          applyPolicySignals(p, state.asrFinals.concat([p.text]).join(" ").trim());
          renderLiveUserBubble();
        }
        break;

      case "ASRFinal":
        if (typeof p.text === "string" && p.text.trim()) {
          state.asrFinals.push(p.text.trim());
          state.asrInterim = "";
          applyPolicySignals(p, state.asrFinals.join(" ").trim());
          renderLiveUserBubble();
        }
        break;

      case "TurnEvaluated":
        if (p.discarded === "empty_transcript") {
          setStage("listening", "Discarded empty noise");
          setDetector("detVad", "detVadText", "", `Idle (noise discarded · ×${state.hits.vad})`);
          state.speechEndedAt = 0;
          $("silenceBar").style.width = "0%";
          if (state.liveUserBubble) {
            state.liveUserBubble.row.remove();
            state.liveUserBubble = null;
          }
          state.asrFinals = [];
          state.asrInterim = "";
          addTrace("空噪丢弃", "", "VAD 触发但无有效文本，忽略本次停顿", null, null);
          break;
        }
        applyPolicySignals(p, state.asrFinals.concat(state.asrInterim ? [state.asrInterim] : []).join(" ").trim());
        if (typeof p.eou_prob === "number") {
          const pct = Math.max(0, Math.min(100, p.eou_prob * 100));
          state.lastTurnMeta.eouProb = p.eou_prob;
          state.lastTurnMeta.inferMs = p.infer_ms || e.latency_ms || null;
          $("eouBar").style.width = pct.toFixed(1) + "%";
          const inferTxt = state.lastTurnMeta.inferMs ? ` · ${Math.round(state.lastTurnMeta.inferMs)}ms` : "";
          $("eouVal").textContent = `${pct.toFixed(1)}%${inferTxt}`;
          $("waveMarker").textContent = `EOU ${pct.toFixed(0)}% → W ${Math.round(state.targetWindowMs)}ms`;
          addTrace(
            "EOU",
            "live-asr",
            `p=${pct.toFixed(1)}%${inferTxt} → W=${Math.round(state.targetWindowMs)}ms`,
            `EOU ${pct.toFixed(0)}%`,
            "#22d3ee"
          );
        }
        break;

      case "TurnCommitted":
        applyPolicySignals(p, "");
        state.speechEndedAt = 0;
        $("silenceBar").style.width = "100%";
        $("silenceBar").style.background = "var(--emerald)";
        if (typeof e.latency_ms === "number") {
          $("silenceVal").textContent = `Committed @ ${Math.round(e.latency_ms)} ms`;
          $("latS1").textContent = `${Math.round(e.latency_ms)}ms`;
          if (state.lastCommittedUserBubble) {
            updateUserBubbleTags(state.lastCommittedUserBubble.meta, false, e.latency_ms);
          }
          const kindLabel = p.turn_kind && p.turn_kind !== "neutral" ? ` · ${p.turn_kind}` : "";
          addTrace(
            "Turn 提交",
            "terminal",
            `S1=${Math.round(e.latency_ms)}ms${kindLabel}`,
            "Commit",
            "#34d399"
          );
        }
        state.agentStreamText = "";
        state.agentSpeaking = false;
        state.agentPlayedMs = 0;
        state.agentSpokenIdx = 0;
        setStage("thinking", "Turn Committed · Waiting LLM");
        setDetector("detVad", "detVadText", "", `Committed (×${state.hits.vad})`);
        showLiveAgentStatus("Thinking…", "THINKING");
        break;

      case "LLMFirstToken":
        if (typeof e.latency_ms === "number") {
          $("latS4").textContent = `${Math.round(e.latency_ms)}ms`;
        }
        showLiveAgentStatus("Generating reply…", "GENERATING");
        $("waveMarker").textContent = `LLM TTFT ${Math.round(e.latency_ms || 0)}ms`;
        break;

      case "TTSFirstAudio": {
        state.agentSpeaking = true;
        agentSpeakingSince = performance.now();
        state.agentPlayedMs = 0;
        if (typeof e.gen_id === "number" && e.gen_id > 0) {
          currentGenId = e.gen_id;
          if (player) {
            player.port.postMessage({ type: "set_gen", gen_id: e.gen_id });
          }
        }
        if (activeTransport === "webrtc") {
          rampRemoteVolume(1.0, 0);
        }
        const bargeOn = state.caps && state.caps.barge_in && state.caps.barge_in !== "disabled";
        setStage("agent", `TTS First Audio · E2E ${Math.round(e.latency_ms || 0)}ms`);
        setDetector("detVad", "detVadText", "active-sky", bargeOn ? `Barge-in armed (×${state.hits.vad})` : `Mic muted (Agent TTS · ×${state.hits.vad})`);
        if (state.agentStreamText) {
          renderAgentBubble();
        } else {
          showLiveAgentStatus("Speaking…", "SPEAKING");
        }
        if (typeof p.s1_endpoint_ms === "number") $("latS1").textContent = `${Math.round(p.s1_endpoint_ms)}ms`;
        if (typeof p.s4_generate_ms === "number") $("latS4").textContent = `${Math.round(p.s4_generate_ms)}ms`;
        if (typeof p.s5_tts_ttfb_ms === "number") $("latS5").textContent = `${Math.round(p.s5_tts_ttfb_ms)}ms`;
        if (typeof e.latency_ms === "number") {
          lastAgentE2EMs = Math.round(e.latency_ms);
          $("latE2E").textContent = `${lastAgentE2EMs}ms`;
        }
        break;
      }

      case "InterruptPending":
        setStage("barge_pending", "Interrupt Pending · Ducking audio");
        setDetector("detControl", "detControlText", "active-amber", "Barge-in pending (ducking)");
        addTrace("待确认打断", "hesitation", "检测到叠声，压低音量并判定真打断/反馈词", "待判", "#fb7185");
        break;

      case "BackchannelFiltered":
        setStage("agent", "Backchannel filtered · Resuming TTS");
        setDetector("detControl", "detControlText", "active-emerald", `Backchannel resumed (${p.reason || "backchannel"})`);
        addTrace("反馈词放行", "terminal", `${p.text ? `"${p.text}" ` : ""}(${p.reason || "backchannel"}) → 恢复播报`, "放行", "#10b981");
        break;

      case "EchoSuspected":
        setDetector("detControl", "detControlText", "active-sky", "Echo suspected · Ignored");
        addTrace("回声门控", "digit", `疑似回声泄露 (corr=${typeof p.corr === "number" ? p.corr.toFixed(2) : "?"})，未打断`, "回声", "#38bdf8");
        break;

      case "UserInterrupted":
        setStage("speaking", "User Interrupted · Flushing TTS");
        setDetector("detControl", "detControlText", "active-rose", `User barge-in (${p.reason || "interrupt"})`);
        addTrace("确认打断", "hangup", `原因: ${p.reason || "interrupt"}${typeof p.time_to_stop_ms === "number" ? ` · Stop ${Math.round(p.time_to_stop_ms)}ms` : ""}`, "打断", "#f43f5e");
        break;

      case "TTSCompleted":
        state.agentSpeaking = false;
        agentSpeakingSince = 0;
        pendingEndCall = Boolean(p.end_call);
        if (pendingEndCall) {
          setDetector("detControl", "detControlText", "active-rose", "Farewell [[END_CALL]] · Hanging up");
          addTrace("告别挂断", "hangup", "触发 [[END_CALL]] 自动挂断", "挂断", "#f43f5e");
        }
        setStage("listening", pendingEndCall ? "Farewell complete · Ending call" : "Listening");
        setDetector("detVad", "detVadText", "", `Listening (×${state.hits.vad})`);
        if (!pendingEndCall) {
          $("silenceBar").style.width = "0%";
          $("silenceVal").textContent = `0 / ${Math.round(state.targetWindowMs || 500)} ms`;
        }
        break;

      case "TTSCancelled":
        state.agentSpeaking = false;
        agentSpeakingSince = 0;
        if (p.reason === "late_continuation") {
          removeLiveAgentStatus();
          reopenUserBubbleForContinuation();
          setStage("speaking", "Late continuation · Merging turn");
          setDetector("detControl", "detControlText", "active-amber", `Late continuation (${p.stage || "thinking"})`);
          addTrace("续说打断", "hesitation", `取消生成 (${p.stage || "thinking"}) 并合并续说`, "续说", "#fbbf24");
        } else if (p.reason === "user_barge_in") {
          if (state.liveAgentBubble && state.agentStreamText) {
            const spoken = state.agentSpokenIdx > 0 ? state.agentStreamText.slice(0, state.agentSpokenIdx) : state.agentStreamText;
            finalizeAgentMessage(spoken + "…", { label: "Interrupted", cls: "hangup" });
          } else {
            removeLiveAgentStatus();
          }
          setStage("speaking", "Agent stopped · User speaking");
        }
        break;

      case "UserSilenceTimeout":
        setDetector("detControl", "detControlText", "active-amber", "No-speech silence timeout");
        $("waveMarker").textContent = "User silence timeout";
        addTrace("静音超时", "hesitation", "长时间未检测到用户说话", "超时", "#f59e0b");
        break;

      case "InferenceDegraded": {
        const comp = p.component || "inference";
        const recoverable = comp === "turn_predictor" || comp === "backchannel_classifier";
        if (recoverable) {
          setDetector("detControl", "detControlText", "active-amber", `Fallback: ${comp}`);
          addTrace("优雅降级", "hesitation", `${comp}: ${p.error || "timeout"} (fallback)`, "降级", "#f59e0b");
        } else {
          addSystemNotice(`[${comp} degraded: ${p.error || "unknown"}]`);
          setDetector("detControl", "detControlText", "active-rose", `Degraded: ${comp}`);
          addTrace("降级告警", "hangup", `${comp}: ${p.error || "unknown"}`, "降级", "#f43f5e");
        }
        break;
      }
    }
  }

  function applyCapabilities(caps) {
    if (!caps) return;
    state.caps = caps;
    const parts = [];
    if (caps.vad) parts.push(`VAD:${caps.vad}`);
    if (caps.endpoint) parts.push(`EOU:${caps.endpoint}`);
    if (caps.barge_in) parts.push(`Barge:${caps.barge_in}`);
    if (caps.asr) {
      const multiOpt = $("lang")?.querySelector('option[value="multi"]');
      if (multiOpt) {
        if (caps.asr.startsWith("gladia/")) {
          multiOpt.textContent = "Auto (Multi · Code-Switch)";
        } else if (caps.asr.startsWith("deepgram/")) {
          multiOpt.textContent = "Auto (Multi · excl. 中文)";
        }
      }
    }
    if (parts.length) {
      $("capBadge").textContent = parts.join(" · ");
      $("capBadge").hidden = false;
    }
    if (typeof caps.fixed_ms === "number" && caps.fixed_ms > 0) {
      state.targetWindowMs = caps.fixed_ms;
      $("windowSummary").textContent = `Base: ${caps.fixed_ms} ms`;
      $("silenceVal").textContent = `0 / ${caps.fixed_ms} ms`;
    }
    if (typeof caps.p_lo === "number" && typeof caps.p_hi === "number") {
      const tLo = $("tickPLo");
      const tHi = $("tickPHi");
      tLo.style.left = `${Math.round(caps.p_lo * 100)}%`;
      tLo.title = `p_lo = ${caps.p_lo}`;
      tLo.hidden = false;
      tHi.style.left = `${Math.round(caps.p_hi * 100)}%`;
      tHi.title = `p_hi = ${caps.p_hi}`;
      tHi.hidden = false;
    }
  }

  // ---- Audio Playback ----
  function playFrame(buf) {
    const f = resample(PCM.int16ToFloat(new Int16Array(buf)));
    if (f.length && player) {
      player.port.postMessage(f, [f.buffer]);
      if (state.agentSpeaking) {
        state.agentPlayedMs += 20;
        if (state.agentStreamText) renderAgentBubble();
      }
    }
  }

  // ---- Unified Control & Server Message Handlers (WebRTC + WebSocket) ----
  function sendControl(obj) {
    const raw = JSON.stringify(obj);
    if (dc && dc.readyState === "open") {
      try { dc.send(raw); } catch {}
      return true;
    }
    if (ws && ws.readyState === 1) {
      try { ws.send(raw); } catch {}
      return true;
    }
    return false;
  }

  let remoteVolRaf = 0;

  function rampRemoteVolume(target, durationMs) {
    if (remoteVolRaf) {
      cancelAnimationFrame(remoteVolRaf);
      remoteVolRaf = 0;
    }
    const audioEl = $("remoteAudio");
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
        remoteVolRaf = requestAnimationFrame(step);
      } else {
        remoteVolRaf = 0;
      }
    };
    remoteVolRaf = requestAnimationFrame(step);
  }

  function handlePlayoutControl(m) {
    if (activeTransport === "webrtc") {
      if (m.action === "duck") {
        const g = typeof m.gain === "number" ? Math.max(0, Math.min(1, m.gain)) : 0.02;
        const rampMs = typeof m.ramp_ms === "number" && m.ramp_ms > 0 ? m.ramp_ms : 25;
        rampRemoteVolume(g, rampMs);
      } else if (m.action === "resume") {
        const rampMs = typeof m.ramp_ms === "number" && m.ramp_ms > 0 ? m.ramp_ms : 25;
        rampRemoteVolume(1.0, rampMs);
      } else if (m.action === "flush") {
        const fadeMs = typeof m.fade_out_ms === "number" && m.fade_out_ms > 0 ? m.fade_out_ms : 15;
        rampRemoteVolume(0, fadeMs);
        state.agentSpeaking = false;
        agentSpeakingSince = 0;
        sendControl({
          type: "playout_ack",
          gen_id: m.gen_id || currentGenId || 0,
          played_samples: Math.round(state.agentPlayedMs * 16),
          flushed: true,
        });
      }
      return;
    }
    if (player) {
      player.port.postMessage({
        type: m.action,
        gen_id: m.gen_id,
        gain: m.gain,
        ramp_ms: m.ramp_ms,
        fade_ms: m.fade_out_ms ?? m.fade_ms,
      });
    }
  }

  function handleServerMessage(m) {
    if (m.type === "ready") {
      if (m.language) $("lang").value = m.language;
      if (activeTransport === "websocket" && pctx && typeof m.sample_rate === "number" && m.sample_rate > 0) {
        resample = PCM.makeResampler(m.sample_rate, pctx.sampleRate);
      }
      applyCapabilities(m.capabilities);
      state.live = true;
      callStartedAt = performance.now();
      $("callTimer").textContent = "00:00";
      timerId = setInterval(updateCallTimer, 1000);
      const trLabel = activeTransport === "webrtc" ? "Live · WebRTC" : "Live · WS";
      setStatus(trLabel, "live");
      setStage("listening", "Listening · Speak anytime");
      setDetector("detVad", "detVadText", "", `Listening (×${state.hits.vad})`);
      $("stop").disabled = false;
    } else if (m.type === "language") {
      if (m.language) $("lang").value = m.language;
      setStatus(`Live (${m.language})`, "live");
    } else if (m.type === "transcript_delta") {
      if (m.role === "agent") {
        appendAgentDelta(m.text);
      }
    } else if (m.type === "transcript") {
      if (m.role === "user") {
        commitUserBubble(m.text);
      } else {
        let tag = null;
        if (pendingEndCall) tag = { label: "Auto Hangup", cls: "hangup" };
        else if (lastAgentE2EMs !== null) tag = { label: `E2E ${lastAgentE2EMs}ms` };
        finalizeAgentMessage(m.text, tag);
        lastAgentE2EMs = null;
        pendingEndCall = false;
      }
    } else if (m.type === "playout_control") {
      handlePlayoutControl(m);
    } else if (m.type === "event" && m.event) {
      handleTelemetryEvent(m.event);
    } else if (m.type === "call_end") {
      const reason = m.reason || "auto";
      setStatus(`Ended (${reason})`);
      const label = reason === "agent_hangup"
        ? "Farewell hangup (agent_hangup)"
        : reason === "silence_timeout"
          ? "Auto hangup (silence_timeout)"
          : `Call ended (${reason})`;
      setDetector("detControl", "detControlText", "active-rose", label);
      addTrace("通话结束", "hangup", label, "结束", "#f43f5e");
      addSystemNotice(label);
    } else if (m.type === "error") {
      setStatus("Error", "error");
      addSystemNotice(m.message || "Unknown server error");
    }
  }

  function waitIceGathering(peer, timeoutMs = 2000) {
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

  let rtcSessionId = "";
  let iceRestartAttempts = 0;
  let iceRestartInFlight = false;
  let iceDisconnectTimer = 0;

  async function fetchIceServers(qs) {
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

  async function attemptIceRestart(qs) {
    if (!pc || !rtcSessionId || iceRestartInFlight || iceRestartAttempts >= 2) {
      stop(false);
      return;
    }
    iceRestartInFlight = true;
    iceRestartAttempts++;
    try {
      setStatus(`Reconnecting WebRTC (${iceRestartAttempts}/2)…`);
      const offer = await pc.createOffer({ iceRestart: true });
      await pc.setLocalDescription(offer);
      await waitIceGathering(pc, 2500);
      const rQs = new URLSearchParams();
      rQs.set("id", rtcSessionId);
      if (qs.get("token")) rQs.set("token", qs.get("token"));
      const resp = await fetch(`/rtc/restart?${rQs.toString()}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          sdp: pc.localDescription.sdp,
          type: pc.localDescription.type,
        }),
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const ans = await resp.json();
      await pc.setRemoteDescription({ type: ans.type || "answer", sdp: ans.sdp });
      setStatus("Live · WebRTC", "live");
    } catch {
      stop(false);
    } finally {
      iceRestartInFlight = false;
    }
  }

  async function startWebRTC(trackSettings, audioConstraints, qs) {
    rtcSessionId = "";
    iceRestartAttempts = 0;
    iceRestartInFlight = false;
    clearTimeout(iceDisconnectTimer);
    iceDisconnectTimer = 0;

    ctx = new AudioContext({ latencyHint: "interactive" });
    const micSrc = ctx.createMediaStreamSource(stream);
    micAnalyser = ctx.createAnalyser();
    micAnalyser.fftSize = 256;
    micAnalyser.smoothingTimeConstant = 0.65;
    micSrc.connect(micAnalyser); // not connected to destination: no mic monitoring

    const clientMeta = {
      type: "client_meta",
      mic_hz: trackSettings.sampleRate || ctx.sampleRate,
      play_hz: 16000,
      aec: trackSettings.echoCancellation ?? audioConstraints.echoCancellation,
      ns: trackSettings.noiseSuppression ?? audioConstraints.noiseSuppression,
      agc: trackSettings.autoGainControl ?? audioConstraints.autoGainControl,
      resampler: "webrtc-opus",
    };

    const iceServers = await fetchIceServers(qs);
    pc = new RTCPeerConnection(iceServers.length ? { iceServers } : {});
    stream.getAudioTracks().forEach((track) => pc.addTrack(track, stream));

    dc = pc.createDataChannel("voxflow", { ordered: true });
    dc.onopen = () => {
      setStatus("Connecting…");
      sendControl(clientMeta);
    };
    dc.onmessage = (ev) => {
      if (typeof ev.data === "string") {
        handleServerMessage(JSON.parse(ev.data));
      }
    };
    dc.onclose = () => stop(false);

    pc.ontrack = (ev) => {
      const remoteStream = (ev.streams && ev.streams[0]) ? ev.streams[0] : new MediaStream([ev.track]);
      const audioEl = $("remoteAudio");
      if (audioEl) {
        audioEl.srcObject = remoteStream;
        audioEl.volume = 1.0;
        audioEl.play().catch(() => {});
      }
      // Passive visualizer tap only; never connect to ctx.destination so Chrome WebRTC AEC3 stays active.
      if (ctx) {
        try {
          const remoteSrc = ctx.createMediaStreamSource(remoteStream);
          agentAnalyser = ctx.createAnalyser();
          agentAnalyser.fftSize = 256;
          agentAnalyser.smoothingTimeConstant = 0.65;
          remoteSrc.connect(agentAnalyser);
        } catch {}
      }
    };

    pc.oniceconnectionstatechange = () => {
      if (!pc) return;
      const st = pc.iceConnectionState;
      if (st === "connected" || st === "completed") {
        clearTimeout(iceDisconnectTimer);
        iceDisconnectTimer = 0;
        iceRestartAttempts = 0;
      } else if (st === "failed") {
        clearTimeout(iceDisconnectTimer);
        iceDisconnectTimer = 0;
        attemptIceRestart(qs);
      } else if (st === "disconnected") {
        clearTimeout(iceDisconnectTimer);
        iceDisconnectTimer = setTimeout(() => {
          if (pc && (pc.iceConnectionState === "disconnected" || pc.iceConnectionState === "failed")) {
            attemptIceRestart(qs);
          }
        }, 3000);
      }
    };

    pc.onconnectionstatechange = () => {
      if (!pc) return;
      if (pc.connectionState === "closed") {
        stop(false);
      } else if (pc.connectionState === "failed") {
        attemptIceRestart(qs);
      }
    };

    setStatus("Negotiating WebRTC…");
    const offer = await pc.createOffer();
    await pc.setLocalDescription(offer);
    await waitIceGathering(pc, 2000);

    const qstr = qs.toString();
    const resp = await fetch(`/rtc/offer` + (qstr ? `?${qstr}` : ""), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        sdp: pc.localDescription.sdp,
        type: pc.localDescription.type,
      }),
    });
    if (!resp.ok) {
      const msg = (await resp.text()).trim() || `HTTP ${resp.status}`;
      throw new Error(msg);
    }
    const ans = await resp.json();
    rtcSessionId = ans.session_id || "";
    await pc.setRemoteDescription({ type: ans.type || "answer", sdp: ans.sdp });

    playoutAckTimer = setInterval(() => {
      if (!state.live || !state.agentSpeaking || !agentSpeakingSince) return;
      state.agentPlayedMs = Math.max(0, performance.now() - agentSpeakingSince);
      if (state.agentStreamText) renderAgentBubble();
      sendControl({
        type: "playout_ack",
        gen_id: currentGenId || 0,
        played_samples: Math.round(state.agentPlayedMs * 16),
        flushed: false,
      });
    }, 200);
  }

  async function startWebSocket(trackSettings, audioConstraints, qs) {
    ctx = new AudioContext({ latencyHint: "interactive" });
    await ctx.audioWorklet.addModule("mic-worklet.js");

    try { pctx = new AudioContext({ latencyHint: "interactive", sampleRate: 16000 }); }
    catch { pctx = new AudioContext({ latencyHint: "interactive" }); }
    resample = PCM.makeResampler(16000, pctx.sampleRate);
    await pctx.audioWorklet.addModule("player-worklet.js");

    player = new AudioWorkletNode(pctx, "player-processor", { numberOfOutputs: 1, outputChannelCount: [1] });
    player.port.onmessage = (ev) => {
      const msg = ev.data;
      if (msg && msg.type === "playout_ack") {
        if (state.agentSpeaking && typeof msg.played_samples === "number") {
          state.agentPlayedMs = msg.played_samples / 16;
          if (state.agentStreamText) renderAgentBubble();
        }
        sendControl({
          type: "playout_ack",
          gen_id: msg.gen_id || 0,
          played_samples: msg.played_samples || 0,
          flushed: Boolean(msg.flushed),
        });
      }
    };
    agentAnalyser = pctx.createAnalyser();
    agentAnalyser.fftSize = 256;
    agentAnalyser.smoothingTimeConstant = 0.65;
    player.connect(agentAnalyser);
    agentAnalyser.connect(pctx.destination);
    await pctx.resume();

    const src = ctx.createMediaStreamSource(stream);
    micAnalyser = ctx.createAnalyser();
    micAnalyser.fftSize = 256;
    micAnalyser.smoothingTimeConstant = 0.65;
    node = new AudioWorkletNode(ctx, "mic-processor");
    src.connect(micAnalyser);
    src.connect(node); // not connected to destination: no mic monitoring

    const clientMeta = {
      type: "client_meta",
      mic_hz: ctx.sampleRate,
      play_hz: pctx.sampleRate,
      aec: trackSettings.echoCancellation ?? audioConstraints.echoCancellation,
      ns: trackSettings.noiseSuppression ?? audioConstraints.noiseSuppression,
      agc: trackSettings.autoGainControl ?? audioConstraints.autoGainControl,
      resampler: ctx.sampleRate === 16000 ? "native-16k" : "fir-lpf-linear",
    };

    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    qs.set("in_hz", "16000");
    qs.set("out_hz", String(pctx.sampleRate));
    const qstr = qs.toString();
    ws = new WebSocket(`${proto}//${location.host}/ws` + (qstr ? `?${qstr}` : ""));
    ws.binaryType = "arraybuffer";

    ws.onopen = () => {
      setStatus("Connecting…");
      sendControl(clientMeta);
    };

    ws.onmessage = (ev) => {
      if (typeof ev.data !== "string") {
        playFrame(ev.data);
        return;
      }
      handleServerMessage(JSON.parse(ev.data));
    };

    ws.onclose = () => stop(false);
    ws.onerror = () => setStatus("Connection error", "error");
    node.port.onmessage = (ev) => {
      if (ws && ws.readyState === 1 && ws.bufferedAmount < 256 * 1024) {
        ws.send(ev.data);
      }
    };
  }

  // ---- Call Lifecycle (Preserve all records until browser page refresh!) ----
  async function start() {
    $("start").disabled = true;
    if ($("transport")) $("transport").disabled = true;
    activeTransport = $("transport") ? $("transport").value : "webrtc";
    callSeq++;
    if (callSeq > 1) {
      timelineBaseMs = waveHistory.length ? waveHistory[waveHistory.length - 1].tMs + 1000 : 0;
      addCallDivider(callSeq);
    }
    followLive = true;
    state.asrFinals = [];
    state.asrInterim = "";
    state.liveUserBubble = null;
    state.lastCommittedUserBubble = null;
    state.liveAgentBubble = null;
    state.agentStreamText = "";
    state.agentSpeaking = false;
    state.agentPlayedMs = 0;
    agentSpeakingSince = 0;
    currentGenId = 0;
    lastAgentE2EMs = null;
    pendingEndCall = false;

    try {
      setStatus("Requesting mic…");
      const audioConstraints = {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      };
      stream = await navigator.mediaDevices.getUserMedia({ audio: audioConstraints });
      const trackSettings = stream.getAudioTracks()[0]?.getSettings?.() || {};

      const tok = tokenParam ?? $("token").value;
      const qs = new URLSearchParams();
      if (tok) qs.set("token", tok);
      if ($("lang").value) qs.set("lang", $("lang").value);

      if (activeTransport === "webrtc") {
        await startWebRTC(trackSettings, audioConstraints, qs);
      } else {
        await startWebSocket(trackSettings, audioConstraints, qs);
      }
    } catch (e) {
      setStatus("Failed: " + e.message, "error");
      cleanup();
    }
  }

  function cleanup() {
    state.live = false;
    state.agentSpeaking = false;
    clearInterval(timerId);
    clearInterval(playoutAckTimer);
    clearTimeout(iceDisconnectTimer);
    timerId = 0;
    playoutAckTimer = 0;
    iceDisconnectTimer = 0;
    rtcSessionId = "";
    iceRestartAttempts = 0;
    iceRestartInFlight = false;
    callStartedAt = 0;
    agentSpeakingSince = 0;
    try { dc && dc.close(); } catch {}
    try { pc && pc.close(); } catch {}
    const audioEl = $("remoteAudio");
    if (audioEl) {
      try { audioEl.pause(); } catch {}
      audioEl.srcObject = null;
      audioEl.volume = 1.0;
    }
    try { node && node.disconnect(); } catch {}
    try { micAnalyser && micAnalyser.disconnect(); } catch {}
    try { stream && stream.getTracks().forEach((t) => t.stop()); } catch {}
    try { player && player.disconnect(); } catch {}
    try { agentAnalyser && agentAnalyser.disconnect(); } catch {}
    try { ctx && ctx.close(); } catch {}
    try { pctx && pctx.close(); } catch {}
    dc = pc = node = stream = ctx = pctx = player = micAnalyser = agentAnalyser = null;
    resample = (x) => x;

    // Preserve any in-progress streamed agent text if the call closed mid-reply.
    if (state.liveAgentBubble && state.agentStreamText) {
      finalizeAgentMessage(state.agentStreamText, { label: "Interrupted" });
    } else {
      removeLiveAgentStatus();
    }

    // Freeze waveform & all detection states intact for post-call inspection!
    followLive = false;
    syncScrubber();
    setStage("idle", "Call ended · Drag slider or click trace to inspect");
    $("start").disabled = false;
    $("stop").disabled = true;
    if ($("transport")) $("transport").disabled = false;
  }

  function stop(userInitiated = true) {
    if (userInitiated) {
      sendControl({ type: "hangup" });
    }
    try { ws && ws.close(); } catch {}
    ws = null;
    cleanup();
    if (userInitiated || $("status").textContent.startsWith("Live")) {
      setStatus("Call ended");
    }
  }

  $("start").onclick = start;
  $("stop").onclick = () => stop(true);
  if ($("transport")) {
    $("transport").onchange = () => {
      const hint = $("transportHint");
      if (!hint) return;
      hint.textContent = $("transport").value === "webrtc"
        ? "WebRTC AEC3 active · Speakers or headphones · Preserved until refresh"
        : "WebSocket PCM · Use headphones for best AEC · Preserved until refresh";
    };
  }
  $("lang").onchange = () => {
    if (sendControl({ type: "set_language", language: $("lang").value })) {
      setStatus("Switching language…", "live");
    }
  };
})();
