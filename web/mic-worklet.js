// Captures microphone audio, applies a windowed-sinc anti-aliasing low-pass
// FIR filter when downsampling (e.g. 48 kHz -> 16 kHz), converts to 16 kHz
// mono PCM16, and posts 320-sample (20 ms) frames to the main thread.
function makeLowPassKernel(inRate, targetRate, taps) {
  // Cutoff slightly below target Nyquist (7.2 kHz for 16 kHz output) to suppress
  // aliasing into the speech band before decimation.
  const fc = (targetRate * 0.45) / inRate;
  const half = (taps - 1) / 2;
  const kernel = new Float32Array(taps);
  let sum = 0;
  for (let i = 0; i < taps; i++) {
    const n = i - half;
    const sinc = n === 0 ? 2 * fc : Math.sin(2 * Math.PI * fc * n) / (Math.PI * n);
    // Hann window
    const win = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (taps - 1)));
    kernel[i] = sinc * win;
    sum += kernel[i];
  }
  for (let i = 0; i < taps; i++) kernel[i] /= sum;
  return kernel;
}

class MicProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000; // input samples per output sample
    this.pos = 0;                    // fractional read position into the carry buffer
    this.carry = new Float32Array(0);
    this.out = new Int16Array(320);
    this.n = 0;
    this.kernel = sampleRate > 16000 ? makeLowPassKernel(sampleRate, 16000, 15) : null;
    this.filterState = this.kernel ? new Float32Array(this.kernel.length - 1) : null;
  }

  lowPass(ch) {
    if (!this.kernel) return ch;
    const k = this.kernel;
    const kLen = k.length;
    const stateLen = kLen - 1;
    const ext = new Float32Array(stateLen + ch.length);
    ext.set(this.filterState, 0);
    ext.set(ch, stateLen);
    const out = new Float32Array(ch.length);
    for (let i = 0; i < ch.length; i++) {
      let acc = 0;
      for (let j = 0; j < kLen; j++) {
        acc += ext[i + stateLen - j] * k[j];
      }
      out[i] = acc;
    }
    this.filterState.set(ext.subarray(ext.length - stateLen));
    return out;
  }

  process(inputs) {
    const raw = inputs[0] && inputs[0][0];
    if (!raw) return true;
    const ch = this.lowPass(raw);
    const buf = new Float32Array(this.carry.length + ch.length);
    buf.set(this.carry);
    buf.set(ch, this.carry.length);
    let p = this.pos;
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
