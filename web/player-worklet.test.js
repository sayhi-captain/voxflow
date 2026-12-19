// Run with: node web/player-worklet.test.js
const assert = require("assert");
const fs = require("fs");
let Cls;
global.sampleRate = 16000;
global.AudioWorkletProcessor = class {
  constructor() {
    this.posted = [];
    this.port = { postMessage: (m) => this.posted.push(m) };
  }
};
global.registerProcessor = (_n, c) => { Cls = c; };
eval(fs.readFileSync(__dirname + "/player-worklet.js", "utf8").replace("class PlayerProcessor", "var PlayerProcessor = class PlayerProcessor"));

function mk() { return new Cls(); }
function post(p, arr) { p.port.onmessage({ data: Float32Array.from(arr) }); }
function cmd(p, obj) { p.port.onmessage({ data: obj }); }
function render(p) { const o = new Float32Array(128); p.process([], [[o]]); return o; }
const ramp = (a, n) => Array.from({ length: n }, (_, i) => (a + i) / 100000);
const constWave = (v, n) => Array.from({ length: n }, () => v);

// 1. Waits for the 50 ms prebuffer (800 samples), then plays contiguously, then silence.
let p = mk();
post(p, ramp(0, 320)); post(p, ramp(320, 320)); // 640 < 800
assert.ok(render(p).every((v) => v === 0), "must wait for 50ms prebuffer");
post(p, ramp(640, 320)); // now 960 samples queued
const got = [];
for (let i = 0; i < 8; i++) got.push(...render(p)); // 1024 samples rendered
for (let i = 0; i < 960; i++) assert.ok(Math.abs(got[i] - i / 100000) < 1e-7, "sample " + i + " not contiguous");
assert.ok(got.slice(960).every((v) => v === 0), "silence after underrun");

// 2. After an underrun it re-buffers instead of stuttering on a trickle.
post(p, ramp(0, 100));
assert.ok(render(p).every((v) => v === 0), "should re-buffer, not play 100 samples");

// 3. A tail shorter than the prebuffer still plays after maxWait.
p = mk(); post(p, ramp(0, 200));
let played = 0;
for (let i = 0; i < 20; i++) {
  const o = render(p);
  played += o.filter((v, j) => v !== 0 || (i * 128 + j) === 0).length;
}
assert.ok(played >= 190, "short tail never played: " + played);

// 4. legacy string "flush" drops queued audio immediately.
p = mk(); for (let k = 0; k < 6; k++) post(p, ramp(k * 320, 320));
p.port.onmessage({ data: "flush" });
assert.ok(render(p).every((v) => v === 0));

// 5. duck + resume smoothly ramps gain down to 0.15 and back up to 1.0.
p = mk();
cmd(p, { type: "set_gen", gen_id: 2 });
for (let k = 0; k < 10; k++) post(p, constWave(1.0, 320)); // 3200 samples
let o = render(p);
assert.ok(Math.abs(o[0] - 1.0) < 1e-6, "initial gain should be 1.0");
cmd(p, { type: "duck", gen_id: 2, gain: 0.15, ramp_ms: 20 }); // 320 samples ramp
const ducked = [];
for (let i = 0; i < 4; i++) ducked.push(...render(p)); // 512 samples
assert.ok(ducked[10] < 1.0 && ducked[10] > 0.15, "mid-ramp should be between 0.15 and 1.0");
assert.ok(Math.abs(ducked[400] - 0.15) < 1e-5, "after duck ramp should hold 0.15, got " + ducked[400]);

cmd(p, { type: "resume", gen_id: 2, ramp_ms: 20 });
const resumed = [];
for (let i = 0; i < 4; i++) resumed.push(...render(p));
assert.ok(Math.abs(resumed[400] - 1.0) < 1e-5, "after resume ramp should return to 1.0, got " + resumed[400]);

// 6. structured flush applies 10 ms linear fade-out (160 samples), then silences & emits playout_ack.
p = mk();
cmd(p, { type: "set_gen", gen_id: 3 });
for (let k = 0; k < 10; k++) post(p, constWave(0.8, 320));
render(p); // start playing (128 samples played)
cmd(p, { type: "flush", gen_id: 3, fade_out_ms: 10 }); // 160 samples fade
const faded = [];
for (let i = 0; i < 3; i++) faded.push(...render(p)); // 384 samples
assert.ok(faded[0] < 0.8 && faded[0] > 0.7, "fade starts near 0.8");
assert.ok(faded[80] > 0.3 && faded[80] < 0.5, "fade midpoint around 0.4, got " + faded[80]);
assert.ok(Math.abs(faded[159]) < 0.02, "fade reaches ~0 at sample 159, got " + faded[159]);
assert.ok(faded.slice(160).every((v) => v === 0), "samples after fade-out must be zero");
assert.ok(render(p).every((v) => v === 0), "queue must be empty after fade-out flush");
const acks = p.posted.filter((m) => m.type === "playout_ack" && m.gen_id === 3);
assert.ok(acks.length >= 1, "expected playout_ack on flush");
assert.strictEqual(acks[acks.length - 1].played_samples, 128 + 160, "played_samples must match rendered samples");

console.log("player worklet ok");
