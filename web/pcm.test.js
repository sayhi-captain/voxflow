// Run with: node web/pcm.test.js
const assert = require("assert");
const { int16ToFloat, makeResampler } = require("./pcm.js");

// Chunked resampling must equal one-shot resampling (seamless boundaries).
const N = 16000, inRate = 16000, outRate = 48000;
const sig = new Float32Array(N);
for (let i = 0; i < N; i++) sig[i] = Math.sin(2 * Math.PI * 300 * i / inRate);
const whole = makeResampler(inRate, outRate)(sig);
const rs = makeResampler(inRate, outRate), parts = [];
for (let o = 0; o < N; o += 320) parts.push(rs(sig.subarray(o, Math.min(N, o + 320))));
const chunked = Float32Array.from(parts.flatMap((p) => Array.from(p)));
assert.ok(Math.abs(chunked.length - whole.length) <= 3, `length ${chunked.length} vs ${whole.length}`);
let maxd = 0;
for (let i = 0; i < Math.min(whole.length, chunked.length); i++) maxd = Math.max(maxd, Math.abs(whole[i] - chunked[i]));
assert.ok(maxd < 1e-4, "chunk boundary discontinuity: " + maxd);

// No jump larger than the signal's own slope at any boundary.
let maxStep = 0;
for (let i = 1; i < chunked.length; i++) maxStep = Math.max(maxStep, Math.abs(chunked[i] - chunked[i - 1]));
assert.ok(maxStep < 0.1, "step too large: " + maxStep);

// Identity at equal rates; int16 scaling.
const id = makeResampler(16000, 16000)(sig);
assert.strictEqual(id, sig);
const f = int16ToFloat(Int16Array.of(0, 16384, -32768, 32767));
assert.deepStrictEqual(Array.from(f), [0, 0.5, -1, 32767 / 32768]);
console.log("pcm ok", { maxd, maxStep });
