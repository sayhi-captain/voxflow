import test from "node:test";
import assert from "node:assert/strict";
import { deriveGraphStateAt } from "./arch-graph.js";
import { buildInspectorModel, resolveAutoTheme } from "./inspector.js";

test("deriveGraphStateAt tracks live latency pills and supports time-travel scrub replay", () => {
  const caps = { vad: "silero", fixed_ms: 500, p_lo: 0.35, p_hi: 0.85 };
  const events = [
    { tMs: 1000, type: "VADSpeechStart", stage: "speaking", payload: {}, badgeText: "Speech", summary: "Voice onset" },
    { tMs: 1400, type: "ASRFinal", stage: "speaking", latencyMs: 85, payload: { text: "hello", asr_lag_ms: 85 } },
    { tMs: 1800, type: "VADSpeechEnd", stage: "evaluating", latencyMs: 32, payload: { speech_ms: 800, vad_tail_ms: 32 } },
    {
      tMs: 1920,
      type: "TurnEvaluated",
      stage: "evaluating",
      latencyMs: 28,
      payload: { eou_prob: 0.91, audio_prob: 0.92, text_prob: 0.89, audio_infer_ms: 16, text_infer_ms: 12, uds_rtt_ms: 31, window_ms: 300 },
    },
    { tMs: 1950, type: "SpeculationPromoted", stage: "evaluating", payload: { saved_ms: 140 } },
    { tMs: 2100, type: "TurnCommitted", stage: "thinking", latencyMs: 300, payload: { window_ms: 300 } },
    { tMs: 2340, type: "LLMFirstToken", stage: "thinking", latencyMs: 240, payload: {} },
    { tMs: 2520, type: "TTSFirstAudio", stage: "agent", latencyMs: 720, payload: { s1_endpoint_ms: 300, s4_generate_ms: 240, s5_tts_ttfb_ms: 180 } },
    { tMs: 3100, type: "InterruptPending", stage: "barge_pending", latencyMs: 96, payload: {} },
    { tMs: 3220, type: "BackchannelFiltered", stage: "agent", latencyMs: 24, payload: { bc_infer_ms: 24, text: "uh-huh", confidence: 0.93 } },
  ];

  // 1. Scrub at EOU evaluation moment (t=1960ms): UDS & EOU nodes lit, latency pills & inspector snapshot populated.
  const atEou = deriveGraphStateAt(1960, events, caps, "idle", false);
  assert.equal(atEou.stage, "evaluating");
  assert.ok(atEou.nodes.n03a.intensity > 0.8);
  assert.ok(atEou.nodes.n05a.intensity > 0.2);
  assert.ok(atEou.nodes.n05b.intensity > 0.2);
  assert.equal(atEou.edges.e_uds_eou.pill, "31ms");
  assert.equal(atEou.edges.e_asr_eou.pill, "85ms");
  assert.equal(atEou.edges.e_eou_gen.pill, "⚡ -140ms");
  assert.equal(atEou.turnLat.e2e, null);
  assert.equal(atEou.snapshot.eou.window_ms, 300);

  const inspEou = buildInspectorModel(atEou, 1960, caps, "zh");
  assert.ok(inspEou.chips.some((c) => c.code === "03A" && c.text.includes("92%") && c.text.includes("89%") && c.text.includes("300ms")));
  assert.ok(inspEou.hero.title.includes("03A"));
  assert.ok(inspEou.modules.some((m) => m.code === "05A"));
  assert.ok(inspEou.modules.some((m) => m.code === "05B"));

  // 2. Scrub at TTS playback moment (t=2600ms): S1/S4/S5/E2E populated and downlink flowing.
  const atTts = deriveGraphStateAt(2600, events, caps, "idle", false);
  assert.equal(atTts.stage, "agent");
  assert.deepEqual(atTts.turnLat, { s1: 300, s4: 240, s5: 180, e2e: 720 });
  assert.equal(atTts.edges.e_tts_out.pill, "E2E 720ms");
  assert.ok(atTts.nodes.n04b.star);

  const inspTts = buildInspectorModel(atTts, 2600, caps, "en");
  assert.ok(inspTts.hero.pill.includes("720ms"));

  // 3. Scrub at Backchannel resolution (t=3260ms): BC UDS latency pill & resumed state shown.
  const atBc = deriveGraphStateAt(3260, events, caps, "idle", false);
  assert.equal(atBc.stage, "agent");
  assert.equal(atBc.edges.e_uds_bc.pill, "BC 24ms");
  assert.equal(atBc.edges.e_barge_ctrl.pill, "Resume");

  const inspBc = buildInspectorModel(atBc, 3260, caps, "zh");
  assert.ok(inspBc.chips.some((c) => c.code === "05C" && c.text.includes("93%")));

  // 4. Scrub backward to t=1450ms: future turn latencies are cleanly absent.
  const backToAsr = deriveGraphStateAt(1450, events, caps, "idle", false);
  assert.equal(backToAsr.stage, "speaking");
  assert.equal(backToAsr.turnLat.s1, null);
  assert.equal(backToAsr.edges.e_tts_out.pill, "");
});

test("deriveGraphStateAt and inspector reflect Phase 6 dual-head Granite-97M, short-circuit gating, and degradation", () => {
  const caps = { vad: "silero", fixed_ms: 750, p_lo: 0.60, p_hi: 0.92 };
  const events = [
    { tMs: 1000, type: "VADSpeechEnd", stage: "evaluating", latencyMs: 32, payload: { speech_ms: 600, vad_tail_ms: 32 } },
    {
      tMs: 1060,
      type: "TurnEvaluated",
      stage: "evaluating",
      latencyMs: 55,
      payload: {
        eou_prob: 0.12,
        audio_prob: 0.12,
        text_prob: 0,
        audio_infer_ms: 52,
        text_infer_ms: 0,
        uds_rtt_ms: 55,
        window_ms: 1350,
        model_version: "smart-turn-v3.2-cpu.onnx+unified-semantic/model_q8.onnx",
      },
    },
    {
      tMs: 1400,
      type: "TurnEvaluated",
      stage: "evaluating",
      latencyMs: 60,
      payload: {
        eou_prob: 0.88,
        audio_prob: 0.84,
        text_prob: 0.93,
        audio_infer_ms: 54,
        text_infer_ms: 3,
        uds_rtt_ms: 60,
        window_ms: 390,
        model_version: "smart-turn-v3.2-cpu.onnx+unified-semantic/model_q8.onnx",
      },
    },
    {
      tMs: 2000,
      type: "InferenceDegraded",
      stage: "evaluating",
      payload: { component: "turn_predictor", error: "timeout" },
    },
  ];

  // Short-circuited EOU: 05B marked Gated instead of firing semantic head.
  const gated = deriveGraphStateAt(1080, events, caps, "idle", false);
  assert.equal(gated.nodes.n05b.metric, "Gated");
  assert.equal(gated.snapshot.eou.short_circuited, true);
  const inspGated = buildInspectorModel(gated, 1080, caps, "zh");
  assert.ok(inspGated.chips.some((c) => c.code === "03A" && c.text.includes("短路")));

  // Dual-head Granite-97M fired: inspector shows Granite-97M chip and 05B module.
  const fused = deriveGraphStateAt(1420, events, caps, "idle", false);
  assert.equal(fused.snapshot.eou.short_circuited, false);
  const inspFused = buildInspectorModel(fused, 1420, caps, "en");
  assert.ok(inspFused.chips.some((c) => c.code === "05B" && c.text.includes("Granite-97M 3ms")));
  assert.ok(inspFused.modules.some((m) => m.code === "05B" && m.name.includes("Granite-97M")));

  // InferenceDegraded pulses amber fallback on 03A and UDS edge.
  const degraded = deriveGraphStateAt(2050, events, caps, "idle", false);
  assert.equal(degraded.edges.e_uds_eou.pill, "Fallback");
  assert.equal(degraded.nodes.n03a.metric, "EOU Fallback");
});

test("resolveAutoTheme switches light during daytime (07:00-18:59) and dark at night", () => {
  assert.equal(resolveAutoTheme(new Date(2026, 0, 1, 6, 59)), "dark");
  assert.equal(resolveAutoTheme(new Date(2026, 0, 1, 7, 0)), "light");
  assert.equal(resolveAutoTheme(new Date(2026, 0, 1, 14, 30)), "light");
  assert.equal(resolveAutoTheme(new Date(2026, 0, 1, 18, 59)), "light");
  assert.equal(resolveAutoTheme(new Date(2026, 0, 1, 19, 0)), "dark");
  assert.equal(resolveAutoTheme(new Date(2026, 0, 1, 23, 15)), "dark");
});
