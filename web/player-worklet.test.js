// Run with: node web/player-worklet.test.js
const assert = require("assert");
const fs = require("fs");
let Cls;
global.sampleRate = 16000;
global.AudioWorkletProcessor = class { constructor() { this.port = {}; } };
global.registerProcessor = (_n, c) => { Cls = c; };
eval(fs.readFileSync(__dirname + "/player-worklet.js", "utf8").replace("class PlayerProcessor", "var PlayerProcessor = class PlayerProcessor") );

function mk() { const p = new Cls(); return p; }
function post(p, arr) { p.port.onmessage({ data: Float32Array.from(arr) }); }
function render(p) { const o = new Float32Array(128); p.process([], [[o]]); return o; }
const ramp = (a, n) => Array.from({ length: n }, (_, i) => (a + i) / 100000);

// 1. Waits for the 100 ms prebuffer, then plays contiguously, then silence.
let p = mk();
post(p, ramp(0, 320)); post(p, ramp(320, 320));
assert.ok(render(p).every((v) => v === 0), "must wait for prebuffer");
for (let k = 2; k < 5; k++) post(p, ramp(k * 320, 320)); // now 1600 samples queued
const got = [];
for (let i = 0; i < 13; i++) got.push(...render(p)); // 1664 samples rendered
for (let i = 0; i < 1600; i++) assert.ok(Math.abs(got[i] - i / 100000) < 1e-7, "sample " + i + " not contiguous");
assert.ok(got.slice(1600).every((v) => v === 0), "silence after underrun");

// 2. After an underrun it re-buffers instead of stuttering on a trickle.
post(p, ramp(0, 100));
assert.ok(render(p).every((v) => v === 0), "should re-buffer, not play 100 samples");

// 3. A tail shorter than the prebuffer still plays after ~60 ms.
p = mk(); post(p, ramp(0, 200));
let played = 0;
for (let i = 0; i < 20; i++) { const o = render(p); played += o.filter((v, j) => v !== 0 || (i * 128 + j) === 0).length; }
assert.ok(played >= 190, "short tail never played: " + played);

// 4. flush drops queued audio.
p = mk(); for (let k = 0; k < 6; k++) post(p, ramp(k * 320, 320));
p.port.onmessage({ data: "flush" });
assert.ok(render(p).every((v) => v === 0));
console.log("player worklet ok");
