// Real-time & time-travel SVG backend architecture visualizer for voxflow.
// Pure event-sourced renderer: derives all 11 node states, 14 edge flows,
// latency pills, per-module inspector snapshot, and HUD ticker at any tMs.

const SVG_NS = "http://www.w3.org/2000/svg";
const DECAY_MS = 900;
const EDGE_DECAY_MS = 1100;

export const TONE_COLORS = {
  idle: "#475569",
  emerald: "#10b981",
  cyan: "#22d3ee",
  amber: "#f59e0b",
  violet: "#a78bfa",
  sky: "#38bdf8",
  rose: "#f43f5e",
};

const NODE_DEFS = [
  { id: "n01a", code: "01A", x: 64,  y: 36,  w: 356, h: 66, tier: 1 },
  { id: "n01b", code: "01B", x: 540, y: 36,  w: 356, h: 66, tier: 1 },
  { id: "n02a", code: "02A", x: 64,  y: 170, w: 356, h: 72, tier: 2 },
  { id: "n02b", code: "02B", x: 540, y: 170, w: 356, h: 72, tier: 2 },
  { id: "n03a", code: "03A", x: 64,  y: 274, w: 356, h: 78, tier: 2, focal: true, meter: true },
  { id: "n03b", code: "03B", x: 540, y: 274, w: 356, h: 78, tier: 2, focal: true },
  { id: "n04a", code: "04A", x: 64,  y: 382, w: 356, h: 72, tier: 2 },
  { id: "n04b", code: "04B", x: 540, y: 382, w: 356, h: 72, tier: 2 },
  { id: "n05a", code: "05A", x: 64,  y: 530, w: 256, h: 62, tier: 3 },
  { id: "n05b", code: "05B", x: 352, y: 530, w: 262, h: 62, tier: 3 },
  { id: "n05c", code: "05C", x: 626, y: 530, w: 260, h: 62, tier: 3 },
];

// Orthogonal rounded paths matching docs/assets/architecture-*.svg topology.
const EDGE_DEFS = [
  { id: "e_aec",        d: "M 540 69 L 420 69",                                           lx: 480, ly: 69,  dashed: true },
  { id: "e_up",         d: "M 242 102 L 242 170",                                         lx: 242, ly: 136 },
  { id: "e_vad_asr",    d: "M 420 206 L 540 206",                                         lx: 480, ly: 206 },
  { id: "e_vad_eou",    d: "M 242 242 L 242 274",                                         lx: 242, ly: 258 },
  { id: "e_asr_barge",  d: "M 718 242 L 718 274",                                         lx: 718, ly: 258 },
  { id: "e_asr_eou",    d: "M 540 226 L 478 226 Q 468 226 468 236 L 468 286 Q 468 296 458 296 L 420 296", lx: 468, ly: 258 },
  { id: "e_eou_barge",  d: "M 420 318 L 540 318",                                         lx: 480, ly: 318 },
  { id: "e_eou_gen",    d: "M 242 352 L 242 382",                                         lx: 242, ly: 367 },
  { id: "e_barge_ctrl", d: "M 718 352 L 718 382",                                         lx: 718, ly: 367 },
  { id: "e_gen_tts",    d: "M 420 418 L 540 418",                                         lx: 480, ly: 418 },
  { id: "e_tts_out",    d: "M 896 418 L 924 418 Q 934 418 934 408 L 934 79 Q 934 69 924 69 L 896 69", lx: 934, ly: 244 },
  { id: "e_uds_eou",    d: "M 64 313 L 34 313 Q 24 313 24 323 L 24 551 Q 24 561 34 561 L 64 561",     lx: 24,  ly: 468, dashed: true },
  { id: "e_uds_sem",    d: "M 320 561 L 352 561",                                         lx: 336, ly: 561, dashed: true },
  { id: "e_uds_bc",     d: "M 812 352 L 812 362 Q 812 370 820 370 L 906 370 Q 914 370 914 378 L 914 551 Q 914 561 906 561 L 886 561", lx: 914, ly: 472, dashed: true },
];

const LABELS = {
  en: {
    tier1: "01 · CLIENT & TELEPHONY EDGE",
    tier2: "02–04 · GO REAL-TIME ORCHESTRATOR (voxflow-server)",
    tier3: "05 · PYTHON MULTI-PROCESS WORKER (ZERO-BASE64 BINARY UDS)",
    dualGroup: "SHARED ONNX SESSION · GRANITE-97M DUAL-HEAD INT8 (93MB · ~3ms)",
    nodes: {
      n01a: ["Audio Ingress", "WebRTC Opus · WS PCM · Twilio"],
      n01b: ["Playout Egress", "WebRTC Track · AEC3 · Ack"],
      n02a: ["Acoustic Frontend", "EchoGate -32dB · Silero v5"],
      n02b: ["Resilient ASR", "Deepgram/Gladia · Failover"],
      n03a: ["Turn Endpointing (EOU)", "dynamic_prob · Sync Barrier"],
      n03b: ["Barge-in & Session", "2-Stage Duck · Escape · Flush"],
      n04a: ["Low-Latency Gen", "Prefetch · LLM Failover · Tools"],
      n04b: ["TTS & Pacer", "WS Pool · Failover · 20ms"],
      n05a: ["Acoustic EOU", "Smart Turn v3.2 · 8.3MB"],
      n05b: ["Semantic EOU Head", "Granite-97M · Gate + Veto"],
      n05c: ["Barge-in BC Head", "Granite-97M · Gray-Zone"],
    },
    edges: {
      e_aec: "AEC3", e_up: "Audio", e_vad_asr: "PCM", e_vad_eou: "VAD",
      e_asr_eou: "ASR", e_asr_barge: "ASR", e_eou_barge: "Sync", e_eou_gen: "Commit",
      e_barge_ctrl: "Ctrl", e_gen_tts: "Stream", e_tts_out: "PCM", e_uds_eou: "UDS",
      e_uds_sem: "Gate", e_uds_bc: "UDS",
    },
  },
  zh: {
    tier1: "01 · 客户端与电话网入口",
    tier2: "02–04 · GO 实时编排内核 (voxflow-server)",
    tier3: "05 · PYTHON 多进程推理 WORKER（零 Base64 二进制 UDS）",
    dualGroup: "单会话共享 ONNX · GRANITE-97M 双头语义 INT8 (93MB · ~3ms)",
    nodes: {
      n01a: ["音频上行入口", "WebRTC Opus · WS PCM · Twilio"],
      n01b: ["音频播控出口", "远端音轨 · 原生 AEC3 · Ack"],
      n02a: ["声学前端", "EchoGate -32dB · Silero v5"],
      n02b: ["弹性 ASR", "流式识别 · 熔断主备切换"],
      n03a: ["轮次判停 (EOU)", "动态概率 · 音文同步屏障"],
      n03b: ["全双工打断与会话", "两阶段 Duck · 逃生词 · Flush"],
      n04a: ["低延迟生成管线", "预取 · LLM 熔断 · 工具"],
      n04b: ["语音合成与播控", "WS 连接池 · 熔断 · 20ms"],
      n05a: ["声学 EOU", "Smart Turn v3.2 · 8.3MB"],
      n05b: ["语义 EOU 头", "Granite-97M · 门控与否决"],
      n05c: ["附和词 BC 头", "Granite-97M · 灰区预过滤"],
    },
    edges: {
      e_aec: "AEC3", e_up: "上行", e_vad_asr: "音频", e_vad_eou: "VAD",
      e_asr_eou: "文本", e_asr_barge: "叠声", e_eou_barge: "仲裁", e_eou_gen: "提交",
      e_barge_ctrl: "播控", e_gen_tts: "分句", e_tts_out: "下行", e_uds_eou: "UDS",
      e_uds_sem: "门控", e_uds_bc: "UDS",
    },
  },
};

function el(tag, attrs = {}, parent = null) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    node.setAttribute(k, String(v));
  }
  if (parent) parent.appendChild(node);
  return node;
}

function fmtMs(v) {
  if (typeof v !== "number" || Number.isNaN(v) || v <= 0) return "";
  return `${Math.round(v)}ms`;
}

function createEmptyDerived() {
  const nodes = {};
  for (const n of NODE_DEFS) {
    nodes[n.id] = { intensity: 0, tone: "idle", metric: "", star: false, meterPct: 0, meterTone: "amber" };
  }
  const edges = {};
  for (const e of EDGE_DEFS) {
    edges[e.id] = { intensity: 0, tone: "idle", pill: "", reverse: false };
  }
  return {
    stage: "idle",
    nodes,
    edges,
    turnLat: { s1: null, s4: null, s5: null, e2e: null },
    lastEvent: null,
    snapshot: {
      vad: { speech_ms: 0, vad_tail_ms: 0, speechEndMs: 0 },
      asr: { text: "", isFinal: false, lag_ms: 0, during_playback: false },
      eou: null,
      prefetch: null,
      barge: null,
      tool: null,
    },
  };
}

function boostNode(state, id, intensity, tone, metric, star = false) {
  const n = state.nodes[id];
  if (!n) return;
  if (intensity >= n.intensity) {
    n.intensity = Math.min(1, intensity);
    if (tone && tone !== "idle") n.tone = tone;
  }
  if (metric) n.metric = metric;
  if (star) n.star = true;
}

function boostEdge(state, id, intensity, tone, pill = "", reverse = false) {
  const e = state.edges[id];
  if (!e) return;
  if (intensity >= e.intensity) {
    e.intensity = Math.min(1, intensity);
    if (tone && tone !== "idle") e.tone = tone;
    e.reverse = reverse;
  }
  if (pill) e.pill = pill;
}

function applyBaselineStage(out, stage, activeCaps, evalState, tMs) {
  if (stage === "listening") {
    boostNode(out, "n01a", 0.35, "cyan", "Mic Armed");
    boostNode(out, "n02a", 0.35, "cyan", activeCaps?.vad ? `VAD · ${activeCaps.vad}` : "VAD Armed");
    boostEdge(out, "e_up", 0.25, "cyan");
  } else if (stage === "speaking") {
    boostNode(out, "n01a", 0.85, "emerald", "Streaming Audio");
    boostNode(out, "n02a", 0.95, "emerald", "Speech Active", true);
    boostNode(out, "n02b", 0.85, "emerald", evalState.lastAsrText || "Transcribing…", true);
    boostEdge(out, "e_up", 0.9, "emerald");
    boostEdge(out, "e_vad_asr", 0.85, "emerald");
    boostEdge(out, "e_vad_eou", 0.45, "emerald");
  } else if (stage === "evaluating") {
    const win = Math.max(1, evalState.windowMs || 500);
    const elapsed = evalState.speechEndMs > 0 ? Math.max(0, tMs - evalState.speechEndMs) : 0;
    const pct = Math.min(100, (elapsed / win) * 100);
    const eouTxt = evalState.eouProb !== null
      ? `EOU ${Math.round(evalState.eouProb * 100)}% · ${Math.round(elapsed)}/${Math.round(win)}ms`
      : `Wait ${Math.round(elapsed)}/${Math.round(win)}ms`;
    boostNode(out, "n03a", 1.0, "amber", out.nodes.n03a.metric || eouTxt, true);
    out.nodes.n03a.meterPct = pct;
    out.nodes.n03a.meterTone = pct >= 90 ? "emerald" : "amber";
    boostNode(out, "n02a", 0.4, "amber", "Silence");
    boostEdge(out, "e_vad_eou", 0.65, "amber");
  } else if (stage === "thinking") {
    boostNode(out, "n04a", 1.0, "violet", evalState.toolName ? `Tool: ${evalState.toolName}` : "LLM Generating…", true);
    boostNode(out, "n03a", 0.45, "emerald", "Committed");
    boostEdge(out, "e_eou_gen", 0.7, "violet");
  } else if (stage === "agent") {
    boostNode(out, "n04b", 0.95, "sky", "Pacing 20ms", true);
    boostNode(out, "n01b", 0.9, "sky", "Playing Audio");
    boostNode(out, "n03b", 0.4, "sky", "Barge Armed");
    boostEdge(out, "e_gen_tts", 0.55, "sky");
    boostEdge(out, "e_tts_out", 0.95, "sky");
    boostEdge(out, "e_aec", 0.45, "cyan");
  } else if (stage === "barge_pending") {
    boostNode(out, "n01a", 0.8, "rose", "Overlap Audio");
    boostNode(out, "n02a", 0.85, "rose", "EchoGate OK");
    boostNode(out, "n03b", 1.0, "rose", "Stage 1 · Ducking", true);
    boostNode(out, "n05c", 0.9, "rose", "Classifying…", true);
    boostNode(out, "n01b", 0.5, "amber", "Ducked (0.02)");
    boostEdge(out, "e_up", 0.8, "rose");
    boostEdge(out, "e_vad_asr", 0.65, "rose");
    boostEdge(out, "e_asr_barge", 0.75, "rose");
    boostEdge(out, "e_uds_bc", 0.95, "rose");
    boostEdge(out, "e_barge_ctrl", 0.85, "amber");
    boostEdge(out, "e_tts_out", 0.5, "amber");
  }
}

function applyTurnEvent(out, ev, dt, evalState) {
  const p = ev.payload || {};
  const snap = out.snapshot;
  const pulse = dt >= 0 && dt <= DECAY_MS ? 1 - dt / DECAY_MS : 0;
  const edgePulse = dt >= 0 && dt <= EDGE_DECAY_MS ? 1 - dt / EDGE_DECAY_MS : 0;

  switch (ev.type) {
    case "VADSpeechStart":
      evalState.speechEndMs = 0;
      evalState.eouProb = null;
      evalState.toolName = "";
      evalState.lastAsrText = "";
      out.turnLat = { s1: null, s4: null, s5: null, e2e: null };
      snap.vad = { speech_ms: 0, vad_tail_ms: 0, speechEndMs: 0 };
      snap.eou = null;
      snap.prefetch = null;
      snap.tool = null;
      if (pulse > 0) {
        boostNode(out, "n01a", pulse, "emerald", "Voice Onset");
        boostNode(out, "n02a", pulse, "emerald", "VAD SpeechStart");
        boostEdge(out, "e_up", edgePulse, "emerald");
      }
      break;

    case "VADSpeechEnd": {
      evalState.speechEndMs = ev.tMs;
      snap.vad = {
        speech_ms: p.speech_ms || 0,
        vad_tail_ms: p.vad_tail_ms || ev.latencyMs || 0,
        speechEndMs: ev.tMs,
      };
      const tail = fmtMs(p.vad_tail_ms || ev.latencyMs);
      if (tail) boostEdge(out, "e_vad_eou", Math.max(edgePulse, 0.25), "amber", tail);
      if (pulse > 0) {
        const sp = p.speech_ms ? `${Math.round(p.speech_ms)}ms` : "Pause";
        boostNode(out, "n02a", pulse, "amber", `Speech ${sp}`);
      }
      break;
    }

    case "ASRPartial":
    case "ASRFinal": {
      if (p.text) {
        evalState.lastAsrText = p.text.slice(0, 18);
        snap.asr = {
          text: p.text,
          isFinal: ev.type === "ASRFinal",
          lag_ms: p.asr_lag_ms || ev.latencyMs || 0,
          during_playback: Boolean(p.during_playback),
        };
      }
      if (typeof p.window_ms === "number" && p.window_ms > 0) evalState.windowMs = p.window_ms;
      const lag = fmtMs(p.asr_lag_ms || ev.latencyMs);
      const pill = lag || (ev.type === "ASRFinal" ? "Final" : "Partial");
      const targetEdge = p.during_playback ? "e_asr_barge" : "e_asr_eou";
      boostEdge(out, targetEdge, Math.max(edgePulse, 0.25), ev.type === "ASRFinal" ? "emerald" : "cyan", pill);
      if (pulse > 0) {
        boostNode(out, "n02b", pulse, ev.type === "ASRFinal" ? "emerald" : "cyan",
          lag ? `${ev.type === "ASRFinal" ? "Final" : "Partial"} · ${lag}` : (ev.type === "ASRFinal" ? "Finalized" : "Streaming"));
        boostEdge(out, "e_vad_asr", edgePulse, "emerald");
      }
      break;
    }

    case "TurnEvaluated": {
      if (p.discarded === "empty_transcript") {
        if (pulse > 0) boostNode(out, "n02a", pulse, "idle", "Noise Discarded");
        break;
      }
      if (typeof p.window_ms === "number" && p.window_ms > 0) evalState.windowMs = p.window_ms;
      if (typeof p.eou_prob === "number") {
        evalState.eouProb = p.eou_prob;
        const hasTextScore = typeof p.text_prob === "number" && (p.text_prob > 0 || (p.text_infer_ms || 0) > 0);
        snap.eou = {
          eou_prob: p.eou_prob,
          audio_prob: typeof p.audio_prob === "number" ? p.audio_prob : p.eou_prob,
          text_prob: typeof p.text_prob === "number" ? p.text_prob : null,
          audio_infer_ms: p.audio_infer_ms || p.infer_ms || ev.latencyMs || 0,
          text_infer_ms: p.text_infer_ms || 0,
          queue_ms: p.queue_ms || 0,
          uds_rtt_ms: p.uds_rtt_ms || p.infer_ms || ev.latencyMs || 0,
          model_version: p.model_version || "",
          short_circuited: !hasTextScore,
          window_ms: evalState.windowMs,
          turn_kind: p.turn_kind || "neutral",
          digit_mode: Boolean(p.digit_mode),
        };
        const pct = Math.round(p.eou_prob * 100);
        const aPct = Math.round(snap.eou.audio_prob * 100);
        const tPct = hasTextScore ? Math.round(snap.eou.text_prob * 100) : null;
        const aMs = fmtMs(snap.eou.audio_infer_ms);
        const tMsStr = fmtMs(snap.eou.text_infer_ms);
        const rtt = fmtMs(snap.eou.uds_rtt_ms);
        boostEdge(out, "e_uds_eou", Math.max(edgePulse, 0.35), "cyan", rtt || `${pct}%`);
        boostNode(out, "n05a", Math.max(pulse, 0.28), "cyan", `p=${aPct}%${aMs ? " · " + aMs : ""}`);
        if (hasTextScore) {
          boostNode(out, "n05b", Math.max(pulse, 0.28), "cyan", `p=${tPct}%${tMsStr ? " · " + tMsStr : ""}`);
          boostEdge(out, "e_uds_sem", Math.max(edgePulse, 0.3), "cyan", tMsStr || `${tPct}%`);
        } else {
          out.nodes.n05b.metric = "Gated";
        }
        out.nodes.n03a.meterPct = pct;
        out.nodes.n03a.meterTone = pct >= 80 ? "emerald" : "amber";
        if (pulse > 0) {
          boostNode(out, "n03a", pulse, pct >= 80 ? "emerald" : "amber", `EOU ${pct}% · W=${Math.round(evalState.windowMs)}ms`);
        }
      }
      break;
    }

    case "SpeculationStarted":
      snap.prefetch = { status: "running", saved_ms: 0 };
      boostEdge(out, "e_eou_gen", Math.max(edgePulse, 0.4), "violet", "Prefetch");
      if (pulse > 0) boostNode(out, "n04a", Math.max(pulse, 0.6), "violet", "Speculative Prefetch", true);
      break;

    case "SpeculationPromoted": {
      const saved = typeof p.saved_ms === "number" ? `-${Math.round(p.saved_ms)}ms` : "Hit";
      snap.prefetch = { status: "hit", saved_ms: p.saved_ms || 0 };
      boostEdge(out, "e_eou_gen", Math.max(edgePulse, 0.45), "violet", `⚡ ${saved}`);
      if (pulse > 0) boostNode(out, "n04a", pulse, "violet", `Prefetch Hit (${saved})`);
      break;
    }

    case "SpeculationCancelled":
      snap.prefetch = { status: "cancelled", saved_ms: 0 };
      if (pulse > 0) boostNode(out, "n04a", pulse, "amber", "Prefetch Dropped");
      break;

    case "TurnCommitted": {
      const s1 = typeof ev.latencyMs === "number" && ev.latencyMs > 0 ? Math.round(ev.latencyMs) : null;
      if (s1 !== null) out.turnLat.s1 = s1;
      boostEdge(out, "e_eou_gen", Math.max(edgePulse, 0.4), "emerald", s1 !== null ? `S1 ${s1}ms` : "Commit");
      out.nodes.n03a.meterPct = 100;
      out.nodes.n03a.meterTone = "emerald";
      if (pulse > 0) {
        boostNode(out, "n03a", pulse, "emerald", s1 !== null ? `Committed · ${s1}ms` : "Committed");
        boostNode(out, "n04a", Math.max(pulse, 0.7), "violet", "LLM Started", true);
      }
      break;
    }

    case "ToolCallStarted":
      evalState.toolName = p.name || p.tool || "tool";
      snap.tool = { name: evalState.toolName };
      if (pulse > 0) boostNode(out, "n04a", pulse, "violet", `Tool: ${evalState.toolName}`, true);
      break;

    case "LLMFirstToken": {
      const s4 = typeof ev.latencyMs === "number" && ev.latencyMs > 0 ? Math.round(ev.latencyMs) : null;
      if (s4 !== null) out.turnLat.s4 = s4;
      boostEdge(out, "e_gen_tts", Math.max(edgePulse, 0.45), "violet", s4 !== null ? `S4 ${s4}ms` : "First Token");
      if (pulse > 0) {
        boostNode(out, "n04a", pulse, "violet", s4 !== null ? `TTFT ${s4}ms` : "Streaming");
        boostNode(out, "n04b", Math.max(pulse, 0.65), "sky", "Synthesizing…", true);
      }
      break;
    }

    case "TTSFirstAudio": {
      if (typeof p.s1_endpoint_ms === "number") out.turnLat.s1 = Math.round(p.s1_endpoint_ms);
      if (typeof p.s4_generate_ms === "number") out.turnLat.s4 = Math.round(p.s4_generate_ms);
      if (typeof p.s5_tts_ttfb_ms === "number") out.turnLat.s5 = Math.round(p.s5_tts_ttfb_ms);
      if (typeof ev.latencyMs === "number" && ev.latencyMs > 0) out.turnLat.e2e = Math.round(ev.latencyMs);
      const s5Txt = out.turnLat.s5 !== null ? `S5 ${out.turnLat.s5}ms` : "";
      const e2eTxt = out.turnLat.e2e !== null ? `E2E ${out.turnLat.e2e}ms` : "";
      boostEdge(out, "e_tts_out", Math.max(edgePulse, 0.55), "sky", e2eTxt || s5Txt || "Audio");
      if (s5Txt) boostNode(out, "n04b", Math.max(pulse, 0.4), "sky", `TTS TTFB ${out.turnLat.s5}ms`);
      if (pulse > 0) boostNode(out, "n01b", pulse, "sky", e2eTxt || "Playing");
      break;
    }

    case "InterruptPending": {
      const onset = fmtMs(ev.latencyMs);
      snap.barge = { state: "pending", reason: p.reason || "", onset_ms: ev.latencyMs || 0 };
      boostEdge(out, "e_barge_ctrl", Math.max(edgePulse, 0.45), "amber", onset ? `Duck ${onset}` : "Duck");
      boostEdge(out, "e_uds_bc", Math.max(edgePulse, 0.45), "rose", "Classify");
      if (pulse > 0) {
        boostNode(out, "n03b", pulse, "rose", `Stage 1 · Duck${onset ? " " + onset : ""}`, true);
        boostNode(out, "n05c", pulse, "rose", "Evaluating…", true);
      }
      break;
    }

    case "BackchannelFiltered": {
      const bcMs = fmtMs(p.bc_infer_ms || ev.latencyMs);
      snap.barge = {
        state: "backchannel",
        reason: p.reason || "",
        text: p.text || "",
        confidence: typeof p.confidence === "number" ? p.confidence : null,
        bc_infer_ms: p.bc_infer_ms || ev.latencyMs || 0,
        speech_ms: p.speech_ms || 0,
      };
      boostEdge(out, "e_uds_bc", Math.max(edgePulse, 0.4), "emerald", bcMs ? `BC ${bcMs}` : "BC Pass");
      boostEdge(out, "e_barge_ctrl", Math.max(edgePulse, 0.4), "emerald", "Resume");
      if (pulse > 0) {
        boostNode(out, "n05c", pulse, "emerald", bcMs ? `Backchannel · ${bcMs}` : "Backchannel");
        boostNode(out, "n03b", pulse, "emerald", "Resumed AI");
      }
      break;
    }

    case "EchoSuspected":
      snap.barge = { state: "echo", reason: p.reason || "" };
      boostEdge(out, "e_aec", Math.max(edgePulse, 0.5), "cyan", "Echo Blocked");
      if (pulse > 0) boostNode(out, "n02a", pulse, "cyan", "EchoGate Blocked");
      break;

    case "UserInterrupted": {
      const stopMs = fmtMs(p.barge_detect_ms || p.time_to_stop_ms || ev.latencyMs);
      const bcMs = fmtMs(p.bc_infer_ms);
      snap.barge = {
        state: "interrupted",
        reason: p.reason || "",
        text: p.text || "",
        confidence: typeof p.confidence === "number" ? p.confidence : null,
        bc_infer_ms: p.bc_infer_ms || 0,
        barge_detect_ms: p.barge_detect_ms || p.time_to_stop_ms || ev.latencyMs || 0,
        played_ms: p.played_ms || 0,
      };
      boostEdge(out, "e_barge_ctrl", Math.max(edgePulse, 0.6), "rose", stopMs ? `Flush ${stopMs}` : "Flush");
      boostEdge(out, "e_eou_barge", Math.max(edgePulse, 0.5), "rose", "Reset Turn", true);
      if (bcMs) boostEdge(out, "e_uds_bc", Math.max(edgePulse, 0.4), "rose", `Int ${bcMs}`);
      if (pulse > 0) {
        boostNode(out, "n03b", pulse, "rose", stopMs ? `Barge-in · ${stopMs}` : "Barge-in Confirmed");
        boostNode(out, "n04b", pulse, "rose", "Flushed");
        boostNode(out, "n01b", pulse, "rose", "10ms Fade-out");
      }
      break;
    }

    case "TTSCancelled":
      if (p.reason === "late_continuation" || p.reason === "late_partial_final") {
        boostEdge(out, "e_eou_gen", Math.max(edgePulse, 0.5), "amber", "Merged", true);
        if (pulse > 0) boostNode(out, "n04a", pulse, "amber", "Cancelled · Merged");
      }
      break;

    case "InferenceDegraded": {
      const comp = p.component || "";
      if (comp === "backchannel_classifier") {
        boostEdge(out, "e_uds_bc", Math.max(edgePulse, 0.45), "amber", "Fallback");
        if (pulse > 0) boostNode(out, "n03b", pulse, "amber", "BC Fallback");
      } else {
        boostEdge(out, "e_uds_eou", Math.max(edgePulse, 0.45), "amber", "Fallback");
        if (pulse > 0) boostNode(out, "n03a", pulse, "amber", "EOU Fallback");
      }
      break;
    }

    case "TTSCompleted":
      if (p.end_call && pulse > 0) {
        boostNode(out, "n03b", pulse, "rose", "[[END_CALL]] Hangup");
      }
      break;
  }
}

export function deriveGraphStateAt(tMs, events, caps, currentLiveStage, isLive) {
  const out = createEmptyDerived();
  if (!events.length) {
    out.stage = isLive ? (currentLiveStage || "listening") : "idle";
    applyBaselineStage(out, out.stage, caps, { windowMs: caps?.fixed_ms || 750, speechEndMs: 0, eouProb: null, toolName: "", lastAsrText: "" }, tMs);
    return out;
  }

  const evalState = {
    windowMs: caps?.fixed_ms || 750,
    speechEndMs: 0,
    eouProb: null,
    toolName: "",
    lastAsrText: "",
  };

  let stageAtT = "listening";
  let lastEv = null;
  for (let i = 0; i < events.length; i++) {
    const ev = events[i];
    if (ev.tMs > tMs + 1) break;
    lastEv = ev;
    if (ev.stage) stageAtT = ev.stage;
    applyTurnEvent(out, ev, tMs - ev.tMs, evalState);
  }

  out.stage = isLive ? (currentLiveStage || stageAtT) : (lastEv ? stageAtT : "idle");
  out.lastEvent = lastEv;
  applyBaselineStage(out, out.stage, caps, evalState, tMs);
  return out;
}

export class ArchGraph {
  constructor({ container, getLiveTimeMs, getSnapshot, onHudUpdate, onNodeClick }) {
    this.container = container;
    this.getLiveTimeMs = getLiveTimeMs;
    this.getSnapshot = getSnapshot;
    this.onHudUpdate = onHudUpdate;
    this.onNodeClick = onNodeClick;

    this.events = [];
    this.inspectMs = null;
    this.focusedNodeId = null;
    this.lang = "en";
    this.rafId = 0;
    this.nodeEls = {};
    this.edgeEls = {};
    this.tierLabels = {};

    this._buildSvg();
  }

  _buildSvg() {
    this.container.textContent = "";
    const svg = el("svg", {
      viewBox: "0 0 960 620",
      class: "arch-svg",
      role: "img",
      "aria-label": "VoxFlow real-time backend architecture",
    }, this.container);
    this.svg = svg;

    const defs = el("defs", {}, svg);
    const pat = el("pattern", { id: "archDotGrid", width: 20, height: 20, patternUnits: "userSpaceOnUse" }, defs);
    el("circle", { cx: 10, cy: 10, r: 1, class: "arch-dot" }, pat);

    const glow = el("filter", { id: "archGlow", x: "-25%", y: "-25%", width: "150%", height: "150%" }, defs);
    el("feGaussianBlur", { stdDeviation: 3.5, result: "blur" }, glow);
    const merge = el("feMerge", {}, glow);
    el("feMergeNode", { in: "blur" }, merge);
    el("feMergeNode", { in: "SourceGraphic" }, merge);

    el("rect", { x: 0, y: 0, width: 960, height: 620, fill: "url(#archDotGrid)" }, svg);

    const tiers = [
      { key: "tier1", x: 46, y: 12,  w: 868, h: 102 },
      { key: "tier2", x: 46, y: 142, w: 868, h: 326 },
      { key: "tier3", x: 46, y: 492, w: 868, h: 116 },
    ];
    for (const tr of tiers) {
      el("rect", { x: tr.x, y: tr.y, width: tr.w, height: tr.h, rx: 14, class: "arch-tier" }, svg);
      this.tierLabels[tr.key] = el("text", { x: tr.x + 14, y: tr.y + 18, class: "arch-tier-label" }, svg);
    }

    el("rect", { x: 342, y: 514, width: 554, height: 86, rx: 12, class: "arch-dual-group" }, svg);
    this.dualGroupLabel = el("text", { x: 354, y: 525, class: "arch-dual-label" }, svg);

    const edgeLayer = el("g", { class: "arch-edges" }, svg);
    for (const e of EDGE_DEFS) {
      const g = el("g", { class: "arch-edge", "data-edge": e.id }, edgeLayer);
      const base = el("path", {
        d: e.d,
        class: "edge-base" + (e.dashed ? " dashed" : ""),
      }, g);
      const flow = el("path", { d: e.d, class: "edge-flow" }, g);
      const pillGroup = el("g", { class: "edge-pill-group" }, g);
      const pillRect = el("rect", { x: e.lx - 26, y: e.ly - 9, width: 52, height: 18, rx: 9, class: "edge-pill-bg" }, pillGroup);
      const pillText = el("text", { x: e.lx, y: e.ly + 3.5, class: "edge-pill-text" }, pillGroup);
      this.edgeEls[e.id] = { g, base, flow, pillGroup, pillRect, pillText, def: e };
    }

    const nodeLayer = el("g", { class: "arch-nodes" }, svg);
    for (const n of NODE_DEFS) {
      const g = el("g", { class: "arch-node" + (n.focal ? " focal" : ""), "data-node": n.id }, nodeLayer);
      const bg = el("rect", { x: n.x, y: n.y, width: n.w, height: n.h, rx: 10, class: "node-bg" }, g);
      const glowRect = el("rect", { x: n.x, y: n.y, width: n.w, height: n.h, rx: 10, class: "node-glow" }, g);
      const perim = 2 * (n.w + n.h);
      const starRect = el("rect", {
        x: n.x, y: n.y, width: n.w, height: n.h, rx: 10,
        class: "node-star",
        "stroke-dasharray": `72 ${Math.round(perim)}`,
      }, g);
      const dot = el("circle", { cx: n.x + 16, cy: n.y + 20, r: 4, class: "node-dot" }, g);
      const code = el("text", { x: n.x + 28, y: n.y + 23.5, class: "node-code" }, g);
      code.textContent = n.code;
      const title = el("text", { x: n.x + 56, y: n.y + 23.5, class: "node-title" }, g);
      const sub = el("text", { x: n.x + 16, y: n.y + 44, class: "node-sub" }, g);
      const metric = el("text", { x: n.x + n.w - 14, y: n.y + 23.5, class: "node-metric" }, g);

      let meterTrack = null;
      let meterFill = null;
      if (n.meter) {
        meterTrack = el("rect", { x: n.x + 16, y: n.y + n.h - 14, width: n.w - 32, height: 5, rx: 2.5, class: "node-meter-track" }, g);
        meterFill = el("rect", { x: n.x + 16, y: n.y + n.h - 14, width: 0, height: 5, rx: 2.5, class: "node-meter-fill" }, g);
      }

      g.addEventListener("click", (ev) => {
        ev.stopPropagation();
        if (this.onNodeClick) this.onNodeClick(n.id);
      });

      this.nodeEls[n.id] = { g, bg, glowRect, starRect, dot, title, sub, metric, meterTrack, meterFill, def: n, perim };
    }

    this.setLanguage(this.lang, false);
  }

  setLanguage(lang, shouldRender = true) {
    this.lang = lang === "zh" ? "zh" : "en";
    const dict = LABELS[this.lang];
    this.tierLabels.tier1.textContent = dict.tier1;
    this.tierLabels.tier2.textContent = dict.tier2;
    this.tierLabels.tier3.textContent = dict.tier3;
    if (this.dualGroupLabel) this.dualGroupLabel.textContent = dict.dualGroup;

    for (const n of NODE_DEFS) {
      const [title, sub] = dict.nodes[n.id];
      this.nodeEls[n.id].title.textContent = title;
      this.nodeEls[n.id].sub.textContent = sub;
    }
    if (shouldRender) this.renderNow();
  }

  setFocusedNode(nodeId) {
    this.focusedNodeId = nodeId || null;
  }

  recordEvent(ev) {
    this.events.push(ev);
  }

  setInspectTime(tMs) {
    this.inspectMs = typeof tMs === "number" ? tMs : null;
    this.renderNow();
  }

  start() {
    if (this.rafId) return;
    const loop = () => {
      this.renderNow();
      this.rafId = requestAnimationFrame(loop);
    };
    this.rafId = requestAnimationFrame(loop);
  }

  renderNow() {
    const snap = this.getSnapshot();
    const isInspecting = this.inspectMs !== null;
    const tMs = isInspecting ? this.inspectMs : this.getLiveTimeMs();
    const derived = deriveGraphStateAt(tMs, this.events, snap.caps, snap.stage, snap.live && !isInspecting);
    const edgeLabels = LABELS[this.lang].edges;

    this._applyNodes(derived.nodes, tMs);
    this._applyEdges(derived.edges, edgeLabels, tMs);

    if (this.onHudUpdate) {
      this.onHudUpdate(derived, tMs, isInspecting);
    }
  }

  _applyNodes(nodes, tMs) {
    for (const n of NODE_DEFS) {
      const st = nodes[n.id];
      const refs = this.nodeEls[n.id];
      const color = TONE_COLORS[st.tone] || TONE_COLORS.idle;
      const active = st.intensity > 0.05;
      const focused = this.focusedNodeId === n.id;

      refs.g.classList.toggle("active", active);
      refs.g.classList.toggle("focused", focused);
      refs.bg.style.stroke = focused ? "#22d3ee" : (active ? color : "");
      refs.bg.style.strokeOpacity = focused ? "1" : (active ? String(0.35 + st.intensity * 0.65) : "");
      refs.glowRect.style.stroke = color;
      refs.glowRect.style.opacity = active ? String((st.intensity * 0.55).toFixed(2)) : "0";
      refs.dot.style.fill = active ? color : "";
      refs.dot.style.opacity = active ? "1" : "0.35";

      if (st.star) {
        refs.starRect.style.stroke = color;
        refs.starRect.style.opacity = "0.95";
        const offset = -((tMs * 0.22) % (refs.perim + 72));
        refs.starRect.style.strokeDashoffset = offset.toFixed(1);
      } else {
        refs.starRect.style.opacity = "0";
      }

      refs.metric.textContent = st.metric || "";
      refs.metric.style.fill = active ? color : "";

      if (refs.meterFill) {
        const w = ((n.w - 32) * Math.max(0, Math.min(100, st.meterPct))) / 100;
        refs.meterFill.setAttribute("width", w.toFixed(1));
        refs.meterFill.style.fill = TONE_COLORS[st.meterTone] || TONE_COLORS.amber;
      }
    }
  }

  _applyEdges(edges, edgeLabels, tMs) {
    for (const e of EDGE_DEFS) {
      const st = edges[e.id];
      const refs = this.edgeEls[e.id];
      const color = TONE_COLORS[st.tone] || TONE_COLORS.idle;
      const active = st.intensity > 0.05;

      refs.g.classList.toggle("active", active);
      refs.base.style.stroke = active ? color : "";
      refs.base.style.strokeOpacity = active ? String(0.28 + st.intensity * 0.35) : "";

      if (active) {
        refs.flow.style.stroke = color;
        refs.flow.style.opacity = String(Math.min(1, 0.35 + st.intensity * 0.65).toFixed(2));
        const dir = st.reverse ? 1 : -1;
        const offset = dir * ((tMs * 0.045) % 24);
        refs.flow.style.strokeDashoffset = offset.toFixed(1);
      } else {
        refs.flow.style.opacity = "0";
      }

      const label = st.pill || edgeLabels[e.id] || "";
      refs.pillText.textContent = label;
      const pillW = Math.max(40, Math.min(96, label.length * 6.8 + 16));
      refs.pillRect.setAttribute("x", String((e.lx - pillW / 2).toFixed(1)));
      refs.pillRect.setAttribute("width", String(pillW.toFixed(1)));
      refs.pillRect.style.stroke = active && st.pill ? color : "";
      refs.pillText.style.fill = active && st.pill ? color : "";
      refs.pillGroup.classList.toggle("has-metric", Boolean(st.pill));
    }
  }
}
