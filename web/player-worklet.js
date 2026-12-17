// Continuous playback of agent audio. The main thread posts Float32Array
// chunks; this node plays them back to back from a queue, so there is no
// per-frame scheduling and no per-buffer resampling (the context runs at
// 16 kHz when the browser allows it; see pcm.js for the fallback).
//
// A short prebuffer absorbs main-thread jitter. On underrun the node outputs
// silence and re-buffers instead of stuttering.
class PlayerProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.q = [];
    this.cur = null;
    this.pos = 0;
    this.buffered = 0;      // samples queued, including the unread part of cur
    this.playing = false;
    this.waited = 0;        // render quanta spent waiting for the prebuffer
    this.prebuffer = Math.round(sampleRate * 0.10);   // 100 ms
    this.maxWait = Math.round(0.06 * sampleRate / 128); // start a short tail after 60 ms
    this.port.onmessage = (e) => {
      const d = e.data;
      if (d === "flush") { this.q = []; this.cur = null; this.pos = 0; this.buffered = 0; this.playing = false; this.waited = 0; return; }
      this.q.push(d);
      this.buffered += d.length;
      this.waited = 0;
    };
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
        if (!this.cur) { this.playing = false; this.waited = 0; return true; } // underrun: rest of quantum is silence
      }
      out[i] = this.cur[this.pos++];
      this.buffered--;
    }
    return true;
  }
}
registerProcessor("player-processor", PlayerProcessor);
