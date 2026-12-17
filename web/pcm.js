// PCM helpers shared by the page and the node tests.
(function (root) {
  // int16 -> float32 in [-1, 1).
  function int16ToFloat(i16) {
    const f = new Float32Array(i16.length);
    for (let i = 0; i < i16.length; i++) f[i] = i16[i] / 32768;
    return f;
  }
  // Stateful linear resampler for the fallback case where the browser would
  // not give us a 16 kHz playback context. State carries across chunks so
  // chunk boundaries are seamless.
  function makeResampler(inRate, outRate) {
    if (inRate === outRate) return (x) => x;
    const step = inRate / outRate; // input samples advanced per output sample
    let pos = 0;                   // fractional read position; index 0 is `prev`
    let prev = 0, havePrev = false;
    return function (x) {
      if (x.length === 0) return new Float32Array(0);
      let buf;
      if (havePrev) { buf = new Float32Array(x.length + 1); buf[0] = prev; buf.set(x, 1); }
      else { buf = x; pos = 0; }
      const out = [];
      while (pos + 1 < buf.length) {
        const i = Math.floor(pos), f = pos - i;
        out.push(buf[i] * (1 - f) + buf[i + 1] * f);
        pos += step;
      }
      prev = buf[buf.length - 1];
      pos -= buf.length - 1;
      havePrev = true;
      return Float32Array.from(out);
    };
  }
  const api = { int16ToFloat, makeResampler };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.PCM = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
