import { WaveformMonitor, formatTimelineMs } from "./waveform.js";
import { CallTransport } from "./transport.js";

const $ = (id) => document.getElementById(id);
const tokenParam = new URLSearchParams(location.search).get("token");
if (tokenParam === null && location.hash === "#token") $("tokenWrap").hidden = false;

let timerId = 0;
let callStartedAt = 0;
let callSeq = 0;
let lastAgentE2EMs = null;
let pendingEndCall = false;

// ---- Live session UI state ----
const state = {
  live: false,
  stage: "idle", // idle | listening | speaking | evaluating | barge_pending | thinking | agent
  vadActive: false,
  speechEndedAt: 0,
  targetWindowMs: 500,
  caps: null,
  asrFinals: [],
  asrInterim: "",
  liveUserBubble: null,
  lastCommittedUserBubble: null,
  liveAgentBubble: null,
  agentStreamText: "",
  agentSpeaking: false,
  agentPlayedMs: 0,
  agentSpokenIdx: 0,
  lastTurnMeta: {
    turnKind: "neutral",
    digitMode: false,
    windowMs: null,
    eouProb: null,
    inferMs: null,
  },
  hits: {
    vad: 0,
    hesitation: 0,
    terminal: 0,
    digit: 0,
    lastHesitationKey: "",
    lastTerminalKey: "",
    lastDigitKey: "",
  },
  eventCount: 0,
  traceCount: 0,
};

const transport = new CallTransport({
  remoteAudioEl: $("remoteAudio"),
  onStatus: setStatus,
  onMessage: handleServerMessage,
  onPlayoutProgress: (playedMs) => {
    if (!state.agentSpeaking) return;
    state.agentPlayedMs = playedMs;
    if (state.agentStreamText) renderAgentBubble();
  },
  onClosed: () => stop(false),
});

const waveform = new WaveformMonitor({
  canvas: $("waveCanvas"),
  scrubEl: $("waveScrub"),
  scrubTimeEl: $("scrubTime"),
  silenceBarEl: $("silenceBar"),
  silenceValEl: $("silenceVal"),
  getSnapshot: () => ({
    live: state.live,
    stage: state.stage,
    speechEndedAt: state.speechEndedAt,
    targetWindowMs: state.targetWindowMs,
    callStartedAt,
    micAnalyser: transport.micAnalyser,
    agentAnalyser: transport.agentAnalyser,
  }),
});
waveform.start();

// ---- UI helpers ----
function setStatus(text, mode) {
  $("status").textContent = text;
  const dot = $("brandDot");
  dot.classList.remove("live", "error");
  if (mode === "live") dot.classList.add("live");
  else if (mode === "error") dot.classList.add("error");
}

function setStage(stage, markerText) {
  state.stage = stage;
  const badge = $("stageBadge");
  badge.dataset.stage = stage;
  const labels = {
    idle: "IDLE",
    listening: "LISTENING",
    speaking: "USER SPEAKING",
    evaluating: "EVALUATING EOU",
    barge_pending: "BARGE PENDING",
    thinking: "THINKING",
    agent: "AGENT SPEAKING",
  };
  badge.textContent = labels[stage] || stage.toUpperCase();
  if (markerText) $("waveMarker").textContent = markerText;
}

function setDetector(elId, textId, activeClass, text) {
  const el = $(elId);
  el.className = "detector" + (el.classList.contains("wide") ? " wide" : "") + (activeClass ? " " + activeClass : "");
  $(textId).textContent = text;
}

function updateCallTimer() {
  if (!callStartedAt) return;
  const sec = Math.floor((performance.now() - callStartedAt) / 1000);
  const m = String(Math.floor(sec / 60)).padStart(2, "0");
  const s = String(sec % 60).padStart(2, "0");
  $("callTimer").textContent = `${m}:${s}`;
}

function clearEmptyState() {
  const empty = $("emptyState");
  if (empty) empty.remove();
}

function scrollTranscript() {
  const p = $("transcript");
  p.scrollTop = p.scrollHeight;
}

// ---- Persistent Decision Trace Log ----
function addTrace(badgeText, badgeCls, detailText, markerShort, markerColor) {
  const empty = $("traceEmpty");
  if (empty) empty.remove();

  const tMs = markerShort
    ? waveform.recordMarker(markerShort, markerColor, detailText)
    : waveform.currentTimelineMs();
  state.traceCount++;
  $("traceCount").textContent = String(state.traceCount);

  const item = document.createElement("button");
  item.type = "button";
  item.className = "trace-item";
  item.title = "点击定位到声波对应时间点";

  const ts = document.createElement("span");
  ts.className = "trace-ts";
  ts.textContent = formatTimelineMs(tMs);

  const tag = document.createElement("span");
  tag.className = "tag " + (badgeCls || "");
  tag.textContent = badgeText;

  const desc = document.createElement("span");
  desc.className = "trace-desc";
  desc.textContent = detailText;

  item.append(ts, tag, desc);
  item.onclick = () => waveform.jumpTo(tMs);

  const list = $("traceList");
  list.append(item);
  list.scrollTop = list.scrollHeight;
}

function addCallDivider(num) {
  clearEmptyState();
  const row = document.createElement("div");
  row.className = "call-divider";
  row.textContent = `Call #${num}`;
  $("transcript").append(row);
  scrollTranscript();

  const empty = $("traceEmpty");
  if (empty) empty.remove();
  const tDiv = document.createElement("div");
  tDiv.className = "trace-divider";
  tDiv.textContent = `── Call #${num} ──`;
  $("traceList").append(tDiv);
}

function applyPolicySignals(payload, snippet) {
  if (!payload) return;
  const kind = payload.turn_kind || "";
  const digit = Boolean(payload.digit_mode);
  const winMs = typeof payload.window_ms === "number" ? payload.window_ms : null;

  if (winMs !== null && winMs > 0) {
    state.targetWindowMs = winMs;
    state.lastTurnMeta.windowMs = winMs;
    $("windowSummary").textContent = `Window: ${Math.round(winMs)} ms`;
    if (state.stage !== "evaluating") {
      $("silenceVal").textContent = `0 / ${Math.round(winMs)} ms`;
    }
  }

  const preview = snippet ? `"${snippet.slice(0, 24)}"` : "";

  if (kind) {
    state.lastTurnMeta.turnKind = kind;
    if (kind === "hesitation") {
      const key = `${callSeq}:${snippet || ""}:${winMs || ""}`;
      if (state.hits.lastHesitationKey !== key) {
        state.hits.lastHesitationKey = key;
        state.hits.hesitation++;
        addTrace(
          "停顿词",
          "hesitation",
          `${preview || "Hesitation"} → ${winMs ? `延长至 ${Math.round(winMs)}ms` : "窗口延长"}`,
          "停顿",
          "#f59e0b"
        );
      }
      setDetector(
        "detHesitation",
        "detHesitationText",
        "active-amber",
        `×${state.hits.hesitation} · ${preview || "Matched"} ${winMs ? `(${Math.round(winMs)}ms)` : ""}`
      );
    } else if (kind === "terminal") {
      const key = `${callSeq}:${snippet || ""}:${winMs || ""}`;
      if (state.hits.lastTerminalKey !== key) {
        state.hits.lastTerminalKey = key;
        state.hits.terminal++;
        addTrace(
          "告别词",
          "terminal",
          `${preview || "Farewell"} → ${winMs ? `收紧至 ${Math.round(winMs)}ms` : "窗口收紧"}`,
          "告别",
          "#10b981"
        );
      }
      setDetector(
        "detTerminal",
        "detTerminalText",
        "active-emerald",
        `×${state.hits.terminal} · ${preview || "Matched"} ${winMs ? `(${Math.round(winMs)}ms)` : ""}`
      );
    }
  }

  state.lastTurnMeta.digitMode = digit;
  if (digit) {
    const key = `${callSeq}:${snippet || ""}`;
    if (state.hits.lastDigitKey !== key) {
      state.hits.lastDigitKey = key;
      state.hits.digit++;
      addTrace(
        "数字听写",
        "digit",
        `${preview || "Digit sequence"} → ${winMs ? `延长至 ${Math.round(winMs)}ms` : "窗口延长"}`,
        "数字",
        "#38bdf8"
      );
    }
    setDetector(
      "detDigit",
      "detDigitText",
      "active-sky",
      `×${state.hits.digit} · ${winMs ? `hold ${Math.round(winMs)}ms` : "Active"}`
    );
  }
}

// ---- Streaming User Transcript Rendering ----
function setBubbleMeta(metaEl, roleText, tagText, tagClass, tagFirst) {
  metaEl.textContent = "";
  const role = document.createElement("span");
  role.className = "bubble-role";
  role.textContent = roleText;
  const tag = document.createElement("span");
  tag.className = tagClass;
  tag.textContent = tagText;
  if (tagFirst) {
    metaEl.append(tag, role);
  } else {
    metaEl.append(role, tag);
  }
}

function ensureLiveUserBubble() {
  clearEmptyState();
  if (state.liveUserBubble) return state.liveUserBubble;
  const row = document.createElement("div");
  row.className = "bubble-row user live";

  const meta = document.createElement("div");
  meta.className = "bubble-meta";
  setBubbleMeta(meta, "You", "LIVE ASR", "tag live-asr", true);

  const bubble = document.createElement("div");
  bubble.className = "bubble";

  row.append(meta, bubble);
  $("transcript").append(row);
  state.liveUserBubble = { row, meta, bubble };
  return state.liveUserBubble;
}

function renderLiveUserBubble() {
  const textFinal = state.asrFinals.join(" ").trim();
  const textInterim = state.asrInterim.trim();
  if (!textFinal && !textInterim) return;

  const b = ensureLiveUserBubble();
  b.bubble.textContent = "";
  if (textFinal) {
    const spanFinal = document.createElement("span");
    spanFinal.textContent = textFinal + (textInterim ? " " : "");
    b.bubble.append(spanFinal);
  }
  if (textInterim) {
    const spanInt = document.createElement("span");
    spanInt.className = "asr-interim";
    spanInt.textContent = textInterim;
    b.bubble.append(spanInt);
  }
  const cursor = document.createElement("span");
  cursor.className = "cursor";
  b.bubble.append(cursor);

  updateUserBubbleTags(b.meta, true, null);
  scrollTranscript();
}

function updateUserBubbleTags(metaEl, isLive, s1Ms) {
  metaEl.textContent = "";
  if (isLive) {
    const t = document.createElement("span");
    t.className = "tag live-asr";
    t.textContent = "LIVE ASR";
    metaEl.append(t);
  } else if (typeof s1Ms === "number") {
    const t = document.createElement("span");
    t.className = "tag";
    t.textContent = `S1 ${Math.round(s1Ms)}ms`;
    metaEl.append(t);
  }
  if (state.lastTurnMeta.turnKind === "hesitation") {
    const t = document.createElement("span");
    t.className = "tag hesitation";
    t.textContent = "停顿词";
    metaEl.append(t);
  } else if (state.lastTurnMeta.turnKind === "terminal") {
    const t = document.createElement("span");
    t.className = "tag terminal";
    t.textContent = "告别词";
    metaEl.append(t);
  }
  if (state.lastTurnMeta.digitMode) {
    const t = document.createElement("span");
    t.className = "tag digit";
    t.textContent = "数字听写";
    metaEl.append(t);
  }
  if (!isLive && typeof state.lastTurnMeta.eouProb === "number") {
    const t = document.createElement("span");
    t.className = "tag";
    t.textContent = `EOU ${Math.round(state.lastTurnMeta.eouProb * 100)}%`;
    metaEl.append(t);
  }
  const role = document.createElement("span");
  role.className = "bubble-role";
  role.textContent = "You";
  metaEl.append(role);
}

function commitUserBubble(text) {
  clearEmptyState();
  if (
    !state.liveUserBubble &&
    state.lastCommittedUserBubble &&
    state.lastCommittedUserBubble.row.dataset.text &&
    text.startsWith(state.lastCommittedUserBubble.row.dataset.text)
  ) {
    state.lastCommittedUserBubble.row.dataset.text = text;
    state.lastCommittedUserBubble.bubble.textContent = text;
    state.lastCommittedUserBubble.row.classList.remove("live");
    scrollTranscript();
    return;
  }

  const b = ensureLiveUserBubble();
  b.row.classList.remove("live");
  b.row.dataset.text = text;
  b.bubble.textContent = text;
  updateUserBubbleTags(b.meta, false, null);

  state.lastCommittedUserBubble = b;
  state.liveUserBubble = null;
  state.asrFinals = [];
  state.asrInterim = "";
  scrollTranscript();
}

function reopenUserBubbleForContinuation() {
  if (!state.lastCommittedUserBubble) return;
  const b = state.lastCommittedUserBubble;
  const prevText = b.row.dataset.text || b.bubble.textContent || "";
  b.row.classList.add("live");
  state.liveUserBubble = b;
  state.asrFinals = prevText ? [prevText] : [];
  state.asrInterim = "";
  renderLiveUserBubble();
}

// ---- Streaming Agent Reply Rendering ----
function ensureLiveAgentBubble() {
  clearEmptyState();
  if (state.liveAgentBubble) return state.liveAgentBubble;
  const row = document.createElement("div");
  row.className = "bubble-row agent live";

  const meta = document.createElement("div");
  meta.className = "bubble-meta";
  setBubbleMeta(meta, "Agent", "THINKING", "tag agent-live", false);

  const bubble = document.createElement("div");
  bubble.className = "bubble";

  row.append(meta, bubble);
  $("transcript").append(row);
  state.liveAgentBubble = { row, meta, bubble };
  return state.liveAgentBubble;
}

function showLiveAgentStatus(statusText, badgeLabel) {
  const b = ensureLiveAgentBubble();
  setBubbleMeta(b.meta, "Agent", badgeLabel || "LIVE", "tag agent-live", false);
  if (!state.agentStreamText) {
    b.bubble.textContent = statusText;
  }
  scrollTranscript();
}

function computeSpokenCharIndex(text, playedMs) {
  if (!text || playedMs <= 0) return 0;
  const audibleMs = Math.max(0, playedMs - 90);
  let acc = 0;
  let idx = 0;
  for (const ch of text) {
    const code = ch.codePointAt(0) || 0;
    const isCJK =
      (code >= 0x4e00 && code <= 0x9fff) ||
      (code >= 0x3040 && code <= 0x30ff) ||
      (code >= 0xac00 && code <= 0xd7af);
    const isPause = /[,.!?;:，。！？；：、]/.test(ch);
    const step = isPause ? 210 : isCJK ? 175 : 58;
    acc += step;
    if (acc > audibleMs) break;
    idx += ch.length;
  }
  return idx;
}

function renderAgentBubble() {
  if (!state.liveAgentBubble || !state.agentStreamText) return;
  const b = state.liveAgentBubble;
  const text = state.agentStreamText;
  const spokenIdx = state.agentSpeaking ? computeSpokenCharIndex(text, state.agentPlayedMs) : 0;
  state.agentSpokenIdx = spokenIdx;

  b.row.classList.toggle("speaking", state.agentSpeaking);
  setBubbleMeta(b.meta, "Agent", state.agentSpeaking ? "SPEAKING" : "GENERATING", "tag agent-live", false);

  b.bubble.textContent = "";
  if (spokenIdx > 0) {
    const spoken = document.createElement("span");
    spoken.className = "agent-spoken";
    spoken.textContent = text.slice(0, spokenIdx);
    b.bubble.append(spoken);
  }
  if (spokenIdx < text.length) {
    const unspoken = document.createElement("span");
    unspoken.className = "agent-unspoken";
    unspoken.textContent = text.slice(spokenIdx);
    b.bubble.append(unspoken);
  }
  const cursor = document.createElement("span");
  cursor.className = "cursor agent-cursor";
  b.bubble.append(cursor);
}

function appendAgentDelta(delta) {
  if (!delta) return;
  state.agentStreamText += delta;
  ensureLiveAgentBubble();
  renderAgentBubble();
  scrollTranscript();
}

function removeLiveAgentStatus() {
  state.agentStreamText = "";
  state.agentSpeaking = false;
  state.agentPlayedMs = 0;
  state.agentSpokenIdx = 0;
  if (state.liveAgentBubble) {
    state.liveAgentBubble.row.remove();
    state.liveAgentBubble = null;
  }
}

function finalizeAgentMessage(text, extraTag) {
  clearEmptyState();
  const b = ensureLiveAgentBubble();
  b.row.classList.remove("live", "speaking");
  b.meta.textContent = "";
  const role = document.createElement("span");
  role.className = "bubble-role";
  role.textContent = "Agent";
  b.meta.append(role);
  if (extraTag) {
    const t = document.createElement("span");
    t.className = "tag " + (extraTag.cls || "");
    t.textContent = extraTag.label;
    b.meta.append(t);
  }
  b.bubble.textContent = text;
  state.liveAgentBubble = null;
  state.agentStreamText = "";
  state.agentSpeaking = false;
  state.agentPlayedMs = 0;
  state.agentSpokenIdx = 0;
  scrollTranscript();
}

function addSystemNotice(text) {
  clearEmptyState();
  const row = document.createElement("div");
  row.className = "bubble-row system";
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.textContent = text;
  row.append(bubble);
  $("transcript").append(row);
  scrollTranscript();
}

// ---- Telemetry Event Handler ----
function appendRawEvent(e) {
  state.eventCount++;
  $("eventCount").textContent = String(state.eventCount);
  const d = document.createElement("div");
  d.className = "ev";
  if (e.type === "InferenceDegraded") {
    const comp = e.payload && e.payload.component;
    d.classList.add(comp === "turn_predictor" || comp === "backchannel_classifier" ? "warn" : "err");
  } else if (e.type === "TTSCancelled" || e.type === "UserSilenceTimeout") {
    d.classList.add("warn");
  }
  const ms = e.ts_samples !== undefined ? (e.ts_samples / 16).toFixed(0) : "?";
  let extra = "";
  if (e.payload) {
    if (e.payload.text) extra = ` "${e.payload.text}"`;
    else if (typeof e.payload.eou_prob === "number") extra = ` p=${(e.payload.eou_prob * 100).toFixed(1)}%`;
    else if (e.payload.reason) extra = ` (${e.payload.reason})`;
  }
  d.textContent = `${ms}ms ${e.type || "event"}${extra}`;
  d.title = JSON.stringify(e);
  const p = $("events");
  p.append(d);
  while (p.childElementCount > 400) p.firstChild.remove();
  p.scrollTop = p.scrollHeight;
}

function handleTelemetryEvent(e) {
  appendRawEvent(e);
  const p = e.payload || {};

  switch (e.type) {
    case "VADSpeechStart":
      state.vadActive = true;
      state.speechEndedAt = 0;
      state.hits.vad++;
      $("silenceBar").style.width = "0%";
      $("silenceVal").textContent = `Speaking · target ${Math.round(state.targetWindowMs || 500)} ms`;
      setStage("speaking", "VAD Speech Start");
      setDetector("detVad", "detVadText", "active-emerald", `Speaking (×${state.hits.vad})`);
      addTrace("VAD 开始", "terminal", "检测到人声开始", "VAD+", "#10b981");
      break;

    case "VADSpeechEnd":
      state.vadActive = false;
      state.speechEndedAt = performance.now();
      setStage("evaluating", "VAD Speech End · Evaluating EOU");
      setDetector("detVad", "detVadText", "active-amber", `Silence · Waiting EOU (×${state.hits.vad})`);
      addTrace("VAD 结束", "hesitation", `人声暂停，等待窗口 ${Math.round(state.targetWindowMs || 500)}ms`, "VAD-", "#f59e0b");
      break;

    case "ASRPartial":
      if (typeof p.text === "string" && p.text.trim()) {
        state.asrInterim = p.text;
        applyPolicySignals(p, state.asrFinals.concat([p.text]).join(" ").trim());
        renderLiveUserBubble();
      }
      break;

    case "ASRFinal":
      if (typeof p.text === "string" && p.text.trim()) {
        state.asrFinals.push(p.text.trim());
        state.asrInterim = "";
        applyPolicySignals(p, state.asrFinals.join(" ").trim());
        renderLiveUserBubble();
      }
      break;

    case "TurnEvaluated":
      if (p.discarded === "empty_transcript") {
        setStage("listening", "Discarded empty noise");
        setDetector("detVad", "detVadText", "", `Idle (noise discarded · ×${state.hits.vad})`);
        state.speechEndedAt = 0;
        $("silenceBar").style.width = "0%";
        if (state.liveUserBubble) {
          state.liveUserBubble.row.remove();
          state.liveUserBubble = null;
        }
        state.asrFinals = [];
        state.asrInterim = "";
        addTrace("空噪丢弃", "", "VAD 触发但无有效文本，忽略本次停顿", null, null);
        break;
      }
      applyPolicySignals(p, state.asrFinals.concat(state.asrInterim ? [state.asrInterim] : []).join(" ").trim());
      if (typeof p.eou_prob === "number") {
        const pct = Math.max(0, Math.min(100, p.eou_prob * 100));
        state.lastTurnMeta.eouProb = p.eou_prob;
        state.lastTurnMeta.inferMs = p.infer_ms || e.latency_ms || null;
        $("eouBar").style.width = pct.toFixed(1) + "%";
        const inferTxt = state.lastTurnMeta.inferMs ? ` · ${Math.round(state.lastTurnMeta.inferMs)}ms` : "";
        $("eouVal").textContent = `${pct.toFixed(1)}%${inferTxt}`;
        $("waveMarker").textContent = `EOU ${pct.toFixed(0)}% → W ${Math.round(state.targetWindowMs)}ms`;
        addTrace(
          "EOU",
          "live-asr",
          `p=${pct.toFixed(1)}%${inferTxt} → W=${Math.round(state.targetWindowMs)}ms`,
          `EOU ${pct.toFixed(0)}%`,
          "#22d3ee"
        );
      }
      break;

    case "TurnCommitted":
      applyPolicySignals(p, "");
      state.speechEndedAt = 0;
      $("silenceBar").style.width = "100%";
      $("silenceBar").style.background = "var(--emerald)";
      if (typeof e.latency_ms === "number") {
        $("silenceVal").textContent = `Committed @ ${Math.round(e.latency_ms)} ms`;
        $("latS1").textContent = `${Math.round(e.latency_ms)}ms`;
        if (state.lastCommittedUserBubble) {
          updateUserBubbleTags(state.lastCommittedUserBubble.meta, false, e.latency_ms);
        }
        const kindLabel = p.turn_kind && p.turn_kind !== "neutral" ? ` · ${p.turn_kind}` : "";
        addTrace("Turn 提交", "terminal", `S1=${Math.round(e.latency_ms)}ms${kindLabel}`, "Commit", "#34d399");
      }
      state.agentStreamText = "";
      state.agentSpeaking = false;
      state.agentPlayedMs = 0;
      state.agentSpokenIdx = 0;
      setStage("thinking", "Turn Committed · Waiting LLM");
      setDetector("detVad", "detVadText", "", `Committed (×${state.hits.vad})`);
      showLiveAgentStatus("Thinking…", "THINKING");
      break;

    case "LLMFirstToken":
      if (typeof e.latency_ms === "number") {
        $("latS4").textContent = `${Math.round(e.latency_ms)}ms`;
      }
      showLiveAgentStatus("Generating reply…", "GENERATING");
      $("waveMarker").textContent = `LLM TTFT ${Math.round(e.latency_ms || 0)}ms`;
      break;

    case "TTSFirstAudio": {
      state.agentSpeaking = true;
      state.agentPlayedMs = 0;
      transport.onAgentSpeakingStart(e.gen_id);
      const bargeOn = state.caps && state.caps.barge_in && state.caps.barge_in !== "disabled";
      setStage("agent", `TTS First Audio · E2E ${Math.round(e.latency_ms || 0)}ms`);
      setDetector(
        "detVad",
        "detVadText",
        "active-sky",
        bargeOn ? `Barge-in armed (×${state.hits.vad})` : `Mic muted (Agent TTS · ×${state.hits.vad})`
      );
      if (state.agentStreamText) {
        renderAgentBubble();
      } else {
        showLiveAgentStatus("Speaking…", "SPEAKING");
      }
      if (typeof p.s1_endpoint_ms === "number") $("latS1").textContent = `${Math.round(p.s1_endpoint_ms)}ms`;
      if (typeof p.s4_generate_ms === "number") $("latS4").textContent = `${Math.round(p.s4_generate_ms)}ms`;
      if (typeof p.s5_tts_ttfb_ms === "number") $("latS5").textContent = `${Math.round(p.s5_tts_ttfb_ms)}ms`;
      if (typeof e.latency_ms === "number") {
        lastAgentE2EMs = Math.round(e.latency_ms);
        $("latE2E").textContent = `${lastAgentE2EMs}ms`;
      }
      break;
    }

    case "InterruptPending":
      setStage("barge_pending", "Interrupt Pending · Ducking audio");
      setDetector("detControl", "detControlText", "active-amber", "Barge-in pending (ducking)");
      addTrace("待确认打断", "hesitation", "检测到叠声，压低音量并判定真打断/反馈词", "待判", "#fb7185");
      break;

    case "BackchannelFiltered":
      setStage("agent", "Backchannel filtered · Resuming TTS");
      setDetector("detControl", "detControlText", "active-emerald", `Backchannel resumed (${p.reason || "backchannel"})`);
      addTrace("反馈词放行", "terminal", `${p.text ? `"${p.text}" ` : ""}(${p.reason || "backchannel"}) → 恢复播报`, "放行", "#10b981");
      break;

    case "EchoSuspected":
      setDetector("detControl", "detControlText", "active-sky", "Echo suspected · Ignored");
      addTrace("回声门控", "digit", `疑似回声泄露 (corr=${typeof p.corr === "number" ? p.corr.toFixed(2) : "?"})，未打断`, "回声", "#38bdf8");
      break;

    case "UserInterrupted":
      setStage("speaking", "User Interrupted · Flushing TTS");
      setDetector("detControl", "detControlText", "active-rose", `User barge-in (${p.reason || "interrupt"})`);
      addTrace(
        "确认打断",
        "hangup",
        `原因: ${p.reason || "interrupt"}${typeof p.time_to_stop_ms === "number" ? ` · Stop ${Math.round(p.time_to_stop_ms)}ms` : ""}`,
        "打断",
        "#f43f5e"
      );
      break;

    case "TTSCompleted":
      state.agentSpeaking = false;
      transport.onAgentSpeakingStop();
      pendingEndCall = Boolean(p.end_call);
      if (pendingEndCall) {
        setDetector("detControl", "detControlText", "active-rose", "Farewell [[END_CALL]] · Hanging up");
        addTrace("告别挂断", "hangup", "触发 [[END_CALL]] 自动挂断", "挂断", "#f43f5e");
      }
      setStage("listening", pendingEndCall ? "Farewell complete · Ending call" : "Listening");
      setDetector("detVad", "detVadText", "", `Listening (×${state.hits.vad})`);
      if (!pendingEndCall) {
        $("silenceBar").style.width = "0%";
        $("silenceVal").textContent = `0 / ${Math.round(state.targetWindowMs || 500)} ms`;
      }
      break;

    case "TTSCancelled":
      state.agentSpeaking = false;
      transport.onAgentSpeakingStop();
      if (p.reason === "late_continuation") {
        removeLiveAgentStatus();
        reopenUserBubbleForContinuation();
        setStage("speaking", "Late continuation · Merging turn");
        setDetector("detControl", "detControlText", "active-amber", `Late continuation (${p.stage || "thinking"})`);
        addTrace("续说打断", "hesitation", `取消生成 (${p.stage || "thinking"}) 并合并续说`, "续说", "#fbbf24");
      } else if (p.reason === "user_barge_in") {
        if (state.liveAgentBubble && state.agentStreamText) {
          const spoken = state.agentSpokenIdx > 0 ? state.agentStreamText.slice(0, state.agentSpokenIdx) : state.agentStreamText;
          finalizeAgentMessage(spoken + "…", { label: "Interrupted", cls: "hangup" });
        } else {
          removeLiveAgentStatus();
        }
        setStage("speaking", "Agent stopped · User speaking");
      }
      break;

    case "UserSilenceTimeout":
      setDetector("detControl", "detControlText", "active-amber", "No-speech silence timeout");
      $("waveMarker").textContent = "User silence timeout";
      addTrace("静音超时", "hesitation", "长时间未检测到用户说话", "超时", "#f59e0b");
      break;

    case "InferenceDegraded": {
      const comp = p.component || "inference";
      const recoverable = comp === "turn_predictor" || comp === "backchannel_classifier";
      if (recoverable) {
        setDetector("detControl", "detControlText", "active-amber", `Fallback: ${comp}`);
        addTrace("优雅降级", "hesitation", `${comp}: ${p.error || "timeout"} (fallback)`, "降级", "#f59e0b");
      } else {
        addSystemNotice(`[${comp} degraded: ${p.error || "unknown"}]`);
        setDetector("detControl", "detControlText", "active-rose", `Degraded: ${comp}`);
        addTrace("降级告警", "hangup", `${comp}: ${p.error || "unknown"}`, "降级", "#f43f5e");
      }
      break;
    }
  }
}

function applyCapabilities(caps) {
  if (!caps) return;
  state.caps = caps;
  const parts = [];
  if (caps.vad) parts.push(`VAD:${caps.vad}`);
  if (caps.endpoint) parts.push(`EOU:${caps.endpoint}`);
  if (caps.barge_in) parts.push(`Barge:${caps.barge_in}`);
  if (caps.asr) {
    const multiOpt = $("lang")?.querySelector('option[value="multi"]');
    if (multiOpt) {
      if (caps.asr.startsWith("gladia/")) {
        multiOpt.textContent = "Auto (Multi · Code-Switch)";
      } else if (caps.asr.startsWith("deepgram/")) {
        multiOpt.textContent = "Auto (Multi · excl. 中文)";
      }
    }
  }
  if (parts.length) {
    $("capBadge").textContent = parts.join(" · ");
    $("capBadge").hidden = false;
  }
  if (typeof caps.fixed_ms === "number" && caps.fixed_ms > 0) {
    state.targetWindowMs = caps.fixed_ms;
    $("windowSummary").textContent = `Base: ${caps.fixed_ms} ms`;
    $("silenceVal").textContent = `0 / ${caps.fixed_ms} ms`;
  }
  if (typeof caps.p_lo === "number" && typeof caps.p_hi === "number") {
    const tLo = $("tickPLo");
    const tHi = $("tickPHi");
    tLo.style.left = `${Math.round(caps.p_lo * 100)}%`;
    tLo.title = `p_lo = ${caps.p_lo}`;
    tLo.hidden = false;
    tHi.style.left = `${Math.round(caps.p_hi * 100)}%`;
    tHi.title = `p_hi = ${caps.p_hi}`;
    tHi.hidden = false;
  }
}

function handleServerMessage(m) {
  if (m.type === "ready") {
    if (m.language) $("lang").value = m.language;
    transport.setOutputSampleRate(m.sample_rate);
    applyCapabilities(m.capabilities);
    state.live = true;
    callStartedAt = performance.now();
    $("callTimer").textContent = "00:00";
    timerId = setInterval(updateCallTimer, 1000);
    const trLabel = transport.mode === "webrtc" ? "Live · WebRTC" : "Live · WS";
    setStatus(trLabel, "live");
    setStage("listening", "Listening · Speak anytime");
    setDetector("detVad", "detVadText", "", `Listening (×${state.hits.vad})`);
    $("stop").disabled = false;
  } else if (m.type === "language") {
    if (m.language) $("lang").value = m.language;
    setStatus(`Live (${m.language})`, "live");
  } else if (m.type === "transcript_delta") {
    if (m.role === "agent") {
      appendAgentDelta(m.text);
    }
  } else if (m.type === "transcript") {
    if (m.role === "user") {
      commitUserBubble(m.text);
    } else {
      let tag = null;
      if (pendingEndCall) tag = { label: "Auto Hangup", cls: "hangup" };
      else if (lastAgentE2EMs !== null) tag = { label: `E2E ${lastAgentE2EMs}ms` };
      finalizeAgentMessage(m.text, tag);
      lastAgentE2EMs = null;
      pendingEndCall = false;
    }
  } else if (m.type === "playout_control") {
    if (transport.mode === "webrtc" && m.action === "flush") {
      state.agentSpeaking = false;
    }
    transport.handlePlayoutControl(m);
  } else if (m.type === "event" && m.event) {
    handleTelemetryEvent(m.event);
  } else if (m.type === "call_end") {
    const reason = m.reason || "auto";
    setStatus(`Ended (${reason})`);
    const label = reason === "agent_hangup"
      ? "Farewell hangup (agent_hangup)"
      : reason === "silence_timeout"
        ? "Auto hangup (silence_timeout)"
        : `Call ended (${reason})`;
    setDetector("detControl", "detControlText", "active-rose", label);
    addTrace("通话结束", "hangup", label, "结束", "#f43f5e");
    addSystemNotice(label);
  } else if (m.type === "error") {
    setStatus("Error", "error");
    addSystemNotice(m.message || "Unknown server error");
  }
}

// ---- Call Lifecycle (Preserve all records until browser page refresh!) ----
async function start() {
  $("start").disabled = true;
  if ($("transport")) $("transport").disabled = true;
  const mode = $("transport") ? $("transport").value : "webrtc";
  callSeq++;
  if (callSeq > 1) {
    waveform.beginNextCall();
    addCallDivider(callSeq);
  }
  waveform.setFollowLive(true);
  state.asrFinals = [];
  state.asrInterim = "";
  state.liveUserBubble = null;
  state.lastCommittedUserBubble = null;
  state.liveAgentBubble = null;
  state.agentStreamText = "";
  state.agentSpeaking = false;
  state.agentPlayedMs = 0;
  lastAgentE2EMs = null;
  pendingEndCall = false;

  try {
    const tok = tokenParam ?? $("token").value;
    const qs = new URLSearchParams();
    if (tok) qs.set("token", tok);
    if ($("lang").value) qs.set("lang", $("lang").value);
    await transport.start(mode, qs);
  } catch (e) {
    setStatus("Failed: " + e.message, "error");
    cleanup();
  }
}

function cleanup() {
  state.live = false;
  state.agentSpeaking = false;
  clearInterval(timerId);
  timerId = 0;
  callStartedAt = 0;
  transport.close(false);

  if (state.liveAgentBubble && state.agentStreamText) {
    finalizeAgentMessage(state.agentStreamText, { label: "Interrupted" });
  } else {
    removeLiveAgentStatus();
  }

  waveform.setFollowLive(false);
  setStage("idle", "Call ended · Drag slider or click trace to inspect");
  $("start").disabled = false;
  $("stop").disabled = true;
  if ($("transport")) $("transport").disabled = false;
}

function stop(userInitiated = true) {
  if (userInitiated) {
    transport.close(true);
  }
  cleanup();
  if (userInitiated || $("status").textContent.startsWith("Live")) {
    setStatus("Call ended");
  }
}

$("start").onclick = start;
$("stop").onclick = () => stop(true);
if ($("transport")) {
  $("transport").onchange = () => {
    const hint = $("transportHint");
    if (!hint) return;
    hint.textContent = $("transport").value === "webrtc"
      ? "WebRTC AEC3 active · Speakers or headphones · Preserved until refresh"
      : "WebSocket PCM · Use headphones for best AEC · Preserved until refresh";
  };
}
$("lang").onchange = () => {
  if (transport.sendControl({ type: "set_language", language: $("lang").value })) {
    setStatus("Switching language…", "live");
  }
};
