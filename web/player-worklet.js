// Continuous playback of agent audio. The main thread posts Float32Array
// chunks; this node plays them back to back from a queue, so there is no
// per-frame scheduling and no per-buffer resampling (the context runs at
// 16 kHz when the browser allows it; see pcm.js for the fallback).
//
// Phase 2 full-duplex extensions:
//   - 50 ms prebuffer (keeps time_to_stop well within budget)
//   - Smooth gain ramp for duck / resume (InterruptPending soft ducking)
//   - 10 ms linear fade-out before flush (click-free barge-in stop)
//   - Periodic playout_ack reporting played_samples (16 kHz units) per gen_id
class PlayerProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.q = [];
    this.cur = null;
    this.pos = 0;
    this.buffered = 0;      // samples queued, including the unread part of cur
    this.playing = false;
    this.waited = 0;        // render quanta spent waiting for the prebuffer
    this.prebuffer = Math.round(sampleRate * 0.05);   // 50 ms
    this.maxWait = Math.round(0.05 * sampleRate / 128);

    this.genId = 0;
    this.gain = 1.0;
    this.targetGain = 1.0;
    this.gainStep = 0.0;
    this.rampRemaining = 0;
    this.fadingOut = false;

    this.rawPlayed = 0;
    this.sinceAck = 0;
    this.ackInterval = Math.max(128, Math.round(sampleRate * 0.20)); // ~200 ms

    this.port.onmessage = (e) => {
      const d = e.data;
      if (d === "flush") {
        this._clearQueue();
        return;
      }
      if (d && typeof d === "object" && !(d instanceof Float32Array)) {
        this._handleControl(d);
        return;
      }
      if (this.fadingOut) {
        // Drop late frames arriving while fading out a cancelled generation.
        return;
      }
      this.q.push(d);
      this.buffered += d.length;
      this.waited = 0;
    };
  }

  _emitAck(force) {
    if (this.genId <= 0) return;
    if (!force && this.sinceAck < this.ackInterval) return;
    this.sinceAck = 0;
    if (typeof this.port.postMessage === "function") {
      const played16k = Math.round((this.rawPlayed * 16000) / sampleRate);
      this.port.postMessage({
        type: "playout_ack",
        gen_id: this.genId,
        played_samples: played16k,
      });
    }
  }

  _clearQueue() {
    this.q = [];
    this.cur = null;
    this.pos = 0;
    this.buffered = 0;
    this.playing = false;
    this.waited = 0;
    this.gain = 1.0;
    this.targetGain = 1.0;
    this.gainStep = 0.0;
    this.rampRemaining = 0;
    this.fadingOut = false;
  }

  _startRamp(target, ms) {
    const samples = Math.max(1, Math.round((sampleRate * ms) / 1000));
    this.targetGain = target;
    this.gainStep = (target - this.gain) / samples;
    this.rampRemaining = samples;
  }

  _handleControl(cmd) {
    if (cmd.type === "set_gen") {
      if (typeof cmd.gen_id === "number" && cmd.gen_id !== this.genId) {
        this.genId = cmd.gen_id;
        this.rawPlayed = 0;
        this.sinceAck = 0;
        this.fadingOut = false;
        this.gain = 1.0;
        this.targetGain = 1.0;
        this.rampRemaining = 0;
      }
      return;
    }
    if (cmd.gen_id && this.genId && cmd.gen_id < this.genId) {
      return;
    }
    if (cmd.gen_id && !this.genId) {
      this.genId = cmd.gen_id;
    }
    switch (cmd.type) {
      case "duck": {
        const target = typeof cmd.gain === "number" ? Math.max(0, Math.min(1, cmd.gain)) : 0.15;
        const rampMs = typeof cmd.ramp_ms === "number" && cmd.ramp_ms > 0 ? cmd.ramp_ms : 20;
        this.fadingOut = false;
        this._startRamp(target, rampMs);
        break;
      }
      case "resume": {
        const rampMs = typeof cmd.ramp_ms === "number" && cmd.ramp_ms > 0 ? cmd.ramp_ms : 20;
        this.fadingOut = false;
        this._startRamp(1.0, rampMs);
        break;
      }
      case "flush": {
        const fadeMs = typeof cmd.fade_out_ms === "number" ? cmd.fade_out_ms : 10;
        if (this.playing && this.buffered > 0 && fadeMs > 0) {
          this.fadingOut = true;
          this._startRamp(0.0, fadeMs);
        } else {
          this._emitAck(true);
          this._clearQueue();
        }
        break;
      }
    }
  }

  process(_inputs, outputs) {
    const out = outputs[0][0];
    if (!this.playing) {
      if (this.buffered === 0) return true;
      if (this.buffered >= this.prebuffer || ++this.waited >= this.maxWait) this.playing = true;
      else return true; // output stays zero-filled
    }
    for (let i = 0; i < out.length; i++) {
      if (!this.cur || this.pos >= this.cur.length) {
        this.cur = this.q.shift() || null;
        this.pos = 0;
        if (!this.cur) {
          this._emitAck(true);
          if (this.fadingOut) {
            this._clearQueue();
          } else {
            this.playing = false;
            this.waited = 0;
          }
          return true; // underrun: rest of quantum is silence
        }
      }
      if (this.rampRemaining > 0) {
        this.gain += this.gainStep;
        this.rampRemaining--;
        if (this.rampRemaining === 0) {
          this.gain = this.targetGain;
        }
      }
      out[i] = this.cur[this.pos++] * this.gain;
      this.buffered--;
      this.rawPlayed++;
      this.sinceAck++;
      if (this.fadingOut && this.rampRemaining === 0) {
        this._emitAck(true);
        this._clearQueue();
        return true; // rest of quantum stays zero-filled
      }
    }
    this._emitAck(false);
    return true;
  }
}
registerProcessor("player-processor", PlayerProcessor);
