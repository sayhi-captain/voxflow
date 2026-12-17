// Captures microphone audio, downsamples to 16 kHz mono PCM16 and posts
// 320-sample (20 ms) frames to the main thread.
class MicProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000; // input samples per output sample
    this.pos = 0;                    // fractional read position into the carry buffer
    this.carry = new Float32Array(0);
    this.out = new Int16Array(320);
    this.n = 0;
  }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    const buf = new Float32Array(this.carry.length + ch.length);
    buf.set(this.carry);
    buf.set(ch, this.carry.length);
    let p = this.pos;
    // Linear interpolation; adequate for speech, and the browser's own
    // low-pass in getUserMedia keeps aliasing low.
    while (p + 1 < buf.length) {
      const i = Math.floor(p), f = p - i;
      const v = buf[i] * (1 - f) + buf[i + 1] * f;
      this.out[this.n++] = Math.max(-32768, Math.min(32767, Math.round(v * 32767)));
      if (this.n === 320) {
        this.port.postMessage(this.out.slice().buffer, []);
        this.n = 0;
      }
      p += this.ratio;
    }
    const keep = Math.floor(p);
    this.carry = buf.slice(keep);
    this.pos = p - keep;
    return true;
  }
}
registerProcessor('mic-processor', MicProcessor);
