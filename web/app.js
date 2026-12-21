import { WaveformMonitor, formatTimelineMs } from "./waveform.js";
import { CallTransport } from "./transport.js";
import { t, getUiLang, setUiLang } from "./i18n.js";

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
  traceSeq: 0,
  lastTraceId: null,
  traces: [], // { id, tMs, badgeText, badgeCls, humanSummary, techDetail, stage, entryEl }
  bubbles: [], // { row, role, tMs, traceId }
  activeTraceEl: null,
  selectedBubbleRow: null,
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
  onSelectTime: (tMs, marker) => {
    inspectTimelineAt(tMs, {
      traceId: marker?.traceId ?? null,
      jumpWave: false,
      focusBubble: true,
    });
  },
});
waveform.start();

// ---- Human-Readable Live Brain & Stepper ----
const STAGE_STEPS = {
  idle: {},
  listening: { listen: "active" },
  speaking: { listen: "active-emerald" },
  evaluating: { eou: "active-amber" },
  barge_pending: { speak: "active-sky", control: "active-rose" },
  thinking: { think: "active-violet" },
  agent: { speak: "active-sky" },
};

function getStageProfile(stage) {
  const map = {
    idle: ["stageIdleBadge", "stageIdleTitle", "stageIdleSub"],
    listening: ["stageListeningBadge", "stageListeningTitle", "stageListeningSub"],
    speaking: ["stageSpeakingBadge", "stageSpeakingTitle", "stageSpeakingSub"],
    evaluating: ["stageEvaluatingBadge", "stageEvaluatingTitle", "stageEvaluatingSub"],
    barge_pending: ["stageBargeBadge", "stageBargeTitle", "stageBargeSub"],
    thinking: ["stageThinkingBadge", "stageThinkingTitle", "stageThinkingSub"],
    agent: ["stageAgentBadge", "stageAgentTitle", "stageAgentSub"],
  };
  const [bKey, tKey, sKey] = map[stage] || map.idle;
  return {
    badge: t(bKey),
    title: t(tKey),
    sub: t(sKey),
    steps: STAGE_STEPS[stage] || {},
  };
}

function updateTransportHint() {
  const hint = $("transportHint");
  const sel = $("transport");
  if (!hint || !sel) return;
  hint.textContent = sel.value === "webrtc" ? t("transportHintWebRTC") : t("transportHintWS");
}

function updateMultiLangOption() {
  const multiOpt = $("lang")?.querySelector('option[value="multi"]');
  if (!multiOpt) return;
  if (state.caps?.asr?.startsWith("gladia/")) {
    multiOpt.textContent = t("langMultiGladia");
  } else if (state.caps?.asr?.startsWith("deepgram/")) {
    multiOpt.textContent = t("langMultiDeepgram");
  } else {
    multiOpt.textContent = t("langMulti");
  }
}

function applyUiLanguage() {
  const lang = getUiLang();
  document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
  document.title = t("pageTitle");

  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const key = el.getAttribute("data-i18n");
    if (key) el.textContent = t(key);
  });

  const toggle = $("uiLangToggle");
  if (toggle) {
    toggle.title = t("uiLangTitle");
    toggle.querySelectorAll(".lang-opt").forEach((opt) => {
      opt.classList.toggle("active", opt.dataset.uiLang === lang);
    });
  }

  updateTransportHint();
  updateMultiLangOption();

  if (!state.live && callSeq === 0) {
    setStatus(t("statusIdle"));
    setStage("idle", t("waveWaiting"));
  } else {
    const profile = getStageProfile(state.stage);
    $("stageBadge").textContent = profile.badge;
    if (!state.live && callSeq > 0) {
      setBrainNarrative(t("brainEndedTitle"), t("brainEndedSub"));
      $("waveMarker").textContent = t("waveEndedHint");
    } else {
      setBrainNarrative(profile.title, profile.sub);
    }
  }
}

function setBrainNarrative(title, sub) {
  if (title) $("brainTitle").textContent = title;
  if (sub) $("brainSub").textContent = sub;
}

function setFocusChip(chipId, valId, text, tone) {
  const chip = $(chipId);
  if (!chip) return;
  chip.className = "focus-chip" + (tone ? " tone-" + tone : "");
  $(valId).textContent = text;
}

function updateTechSummary() {
  const eou = typeof state.lastTurnMeta.eouProb === "number"
    ? `EOU ${Math.round(state.lastTurnMeta.eouProb * 100)}%`
    : "EOU —";
  const e2e = lastAgentE2EMs !== null
    ? `E2E ${lastAgentE2EMs}ms`
    : ($("latE2E")?.textContent && $("latE2E").textContent !== "—" ? `E2E ${$("latE2E").textContent}` : "E2E —");
  const el = $("techSummary");
  if (el) el.textContent = `${eou} · ${e2e}`;
}

function updateStepper(stepMap) {
  const steps = $("pipelineStepper")?.querySelectorAll(".step");
  if (!steps) return;
  steps.forEach((el) => {
    const key = el.dataset.step;
    el.className = "step" + (stepMap && stepMap[key] ? " " + stepMap[key] : "");
  });
}

// ---- UI helpers ----
function setStatus(text, mode) {
  $("status").textContent = text;
  const dot = $("brandDot");
  dot.classList.remove("live", "error");
  if (mode === "live") dot.classList.add("live");
  else if (mode === "error") dot.classList.add("error");
}

function setStage(stage, markerText, customTitle, customSub, extraSteps) {
  state.stage = stage;
  const profile = getStageProfile(stage);
  const badge = $("stageBadge");
  badge.dataset.stage = stage;
  badge.textContent = profile.badge;

  const brainCard = $("brainCard");
  if (brainCard) brainCard.dataset.stage = stage;

  setBrainNarrative(customTitle || profile.title, customSub || profile.sub);
  updateStepper(extraSteps ? { ...profile.steps, ...extraSteps } : profile.steps);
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

// ---- Cross-Navigation: Waveform <-> Transcript <-> Decision Storyline ----
function scrollChildIntoContainer(container, child) {
  if (!container || !child) return;
  const top = child.offsetTop - container.offsetTop;
  const target = top - (container.clientHeight - child.offsetHeight) / 2;
  container.scrollTo({ top: Math.max(0, target), behavior: "smooth" });
}

function setSelectedBubble(row, scroll = false) {
  if (state.selectedBubbleRow && state.selectedBubbleRow !== row) {
    state.selectedBubbleRow.classList.remove("selected");
  }
  state.selectedBubbleRow = row || null;
  if (row) {
    row.classList.add("selected");
    if (scroll) {
      scrollChildIntoContainer($("transcript"), row);
    }
  }
}

function findTraceForTime(tMs, traceId) {
  if (!state.traces.length) return null;
  if (traceId !== null && traceId !== undefined) {
    const exact = state.traces.find((tr) => tr.id === Number(traceId));
    if (exact) return exact;
  }
  let best = state.traces[0];
  let bestDist = Math.abs(best.tMs - tMs);
  for (let i = 1; i < state.traces.length; i++) {
    const d = Math.abs(state.traces[i].tMs - tMs);
    if (d <= bestDist) {
      bestDist = d;
      best = state.traces[i];
    }
  }
  return best;
}

function findBubbleForTime(tMs) {
  if (!state.bubbles.length) return null;
  let best = null;
  let bestDist = 4500;
  for (let i = 0; i < state.bubbles.length; i++) {
    const b = state.bubbles[i];
    if (!b.row.isConnected) continue;
    const d = Math.abs(b.tMs - tMs);
    if (d <= bestDist) {
      bestDist = d;
      best = b;
    }
  }
  return best;
}

function captureMetricsSnapshot() {
  const det = (id, textId) => ({
    cls: $(id)?.className || "detector",
    text: $(textId)?.textContent || "—",
  });
  return {
    windowSummary: $("windowSummary")?.textContent || "Window: —",
    silenceWidth: $("silenceBar")?.style.width || "0%",
    silenceBg: $("silenceBar")?.style.background || "",
    silenceVal: $("silenceVal")?.textContent || "0 / — ms",
    eouWidth: $("eouBar")?.style.width || "0%",
    eouVal: $("eouVal")?.textContent || "—",
    detVad: det("detVad", "detVadText"),
    detHesitation: det("detHesitation", "detHesitationText"),
    detTerminal: det("detTerminal", "detTerminalText"),
    detDigit: det("detDigit", "detDigitText"),
    detControl: det("detControl", "detControlText"),
    latS1: $("latS1")?.textContent || "—",
    latS4: $("latS4")?.textContent || "—",
    latS5: $("latS5")?.textContent || "—",
    latE2E: $("latE2E")?.textContent || "—",
    techSummary: $("techSummary")?.textContent || "EOU — · E2E —",
  };
}

function applyMetricsSnapshot(m) {
  if (!m) return;
  if ($("windowSummary")) $("windowSummary").textContent = m.windowSummary;
  if ($("silenceBar")) {
    $("silenceBar").style.width = m.silenceWidth;
    if (m.silenceBg) $("silenceBar").style.background = m.silenceBg;
  }
  if ($("silenceVal")) $("silenceVal").textContent = m.silenceVal;
  if ($("eouBar")) $("eouBar").style.width = m.eouWidth;
  if ($("eouVal")) $("eouVal").textContent = m.eouVal;

  const setDet = (id, textId, val) => {
    if (!val) return;
    if ($(id)) $(id).className = val.cls;
    if ($(textId)) $(textId).textContent = val.text;
  };
  setDet("detVad", "detVadText", m.detVad);
  setDet("detHesitation", "detHesitationText", m.detHesitation);
  setDet("detTerminal", "detTerminalText", m.detTerminal);
  setDet("detDigit", "detDigitText", m.detDigit);
  setDet("detControl", "detControlText", m.detControl);

  if ($("latS1")) $("latS1").textContent = m.latS1;
  if ($("latS4")) $("latS4").textContent = m.latS4;
  if ($("latS5")) $("latS5").textContent = m.latS5;
  if ($("latE2E")) $("latE2E").textContent = m.latE2E;
  if ($("techSummary")) $("techSummary").textContent = m.techSummary;
}

function inspectTimelineAt(tMs, { traceId = null, bubbleRow = null, jumpWave = false, focusBubble = false } = {}) {
  if (typeof tMs !== "number" || Number.isNaN(tMs)) return;
  if (jumpWave) {
    waveform.jumpTo(tMs);
  } else {
    waveform.setSelectedTime(tMs);
  }

  const tr = findTraceForTime(tMs, traceId);
  if (tr) {
    if (state.activeTraceEl && state.activeTraceEl !== tr.entryEl) {
      state.activeTraceEl.classList.remove("active");
    }
    state.activeTraceEl = tr.entryEl;
    tr.entryEl.classList.add("active");
    tr.entryEl.open = true;
    scrollChildIntoContainer($("traceList"), tr.entryEl);

    const tsText = formatTimelineMs(tr.tMs);
    $("waveMarker").textContent = `${tsText} · ${tr.badgeText} · ${tr.humanSummary}`;

    // Sync the Technical Metrics & Detectors panel to this exact moment.
    if (tr.metrics) {
      applyMetricsSnapshot(tr.metrics);
    }

    if (!state.live) {
      const stage = tr.stage || "idle";
      const brainCard = $("brainCard");
      if (brainCard) brainCard.dataset.stage = stage;
      const badge = $("stageBadge");
      if (badge) {
        badge.dataset.stage = stage;
        badge.textContent = t("inspectBadge", { ts: tsText });
      }
      setBrainNarrative(`${tr.badgeText} · ${tr.humanSummary}`, tr.techDetail || tr.humanSummary);
      updateStepper(STAGE_STEPS[stage] || {});
    }
  }

  if (bubbleRow) {
    setSelectedBubble(bubbleRow, false);
  } else if (focusBubble) {
    const matched = findBubbleForTime(tMs);
    setSelectedBubble(matched ? matched.row : null, Boolean(matched));
  }
}

function makeBubbleInspectable(row, role, tMs, traceId) {
  const safeMs = typeof tMs === "number" ? tMs : waveform.currentTimelineMs();
  row.dataset.tMs = String(safeMs);
  if (traceId !== null && traceId !== undefined) {
    row.dataset.traceId = String(traceId);
  }
  row.classList.add("clickable");
  row.title = t("bubbleInspectTitle", { ts: formatTimelineMs(safeMs) });
  row.onclick = () => {
    const curMs = Number(row.dataset.tMs);
    const curTrace = row.dataset.traceId ? Number(row.dataset.traceId) : null;
    inspectTimelineAt(curMs, { traceId: curTrace, bubbleRow: row, jumpWave: true });
  };

  let rec = state.bubbles.find((b) => b.row === row);
  if (!rec) {
    rec = { row, role, tMs: safeMs, traceId: traceId ?? null };
    state.bubbles.push(rec);
  } else {
    rec.tMs = safeMs;
    if (traceId !== null && traceId !== undefined) rec.traceId = traceId;
  }
}

// ---- Inline Call Milestone Pill in Left Transcript ----
function addMilestone(text, tone, tMs, traceId = state.lastTraceId) {
  clearEmptyState();
  const row = document.createElement("div");
  row.className = "milestone-row";

  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "milestone-btn" + (tone ? " tone-" + tone : "");
  btn.textContent = text;
  const targetMs = typeof tMs === "number" ? tMs : waveform.currentTimelineMs();
  btn.title = t("jumpWave", { ts: formatTimelineMs(targetMs) });
  btn.onclick = () => inspectTimelineAt(targetMs, { traceId, jumpWave: true, focusBubble: true });

  row.append(btn);
  $("transcript").append(row);
  scrollTranscript();
}

// ---- Persistent Expandable Call Storyline ----
function addTrace(badgeText, badgeCls, humanSummary, techDetail, markerShort, markerColor) {
  const empty = $("traceEmpty");
  if (empty) empty.remove();

  const id = ++state.traceSeq;
  state.lastTraceId = id;
  const tMs = markerShort
    ? waveform.recordMarker(markerShort, markerColor, humanSummary, id)
    : waveform.currentTimelineMs();
  state.traceCount++;
  $("traceCount").textContent = String(state.traceCount);

  const entry = document.createElement("details");
  entry.className = "trace-entry";
  entry.dataset.traceId = String(id);
  entry.dataset.tMs = String(tMs);

  const summary = document.createElement("summary");
  summary.addEventListener("click", () => {
    // Sync waveform & highlight when user clicks a storyline item.
    setTimeout(() => {
      if (entry.open) {
        inspectTimelineAt(tMs, { traceId: id, jumpWave: true, focusBubble: true });
      }
    }, 0);
  });

  const ts = document.createElement("span");
  ts.className = "trace-ts";
  ts.textContent = formatTimelineMs(tMs);

  const tag = document.createElement("span");
  tag.className = "tag " + (badgeCls || "");
  tag.textContent = badgeText;

  const desc = document.createElement("span");
  desc.className = "trace-desc";
  desc.textContent = humanSummary;

  const chev = document.createElement("span");
  chev.className = "trace-chevron";
  chev.textContent = "▸";

  summary.append(ts, tag, desc, chev);

  const body = document.createElement("div");
  body.className = "trace-tech-body";

  const tech = document.createElement("span");
  tech.className = "trace-tech-text";
  tech.textContent = techDetail || humanSummary;

  body.append(tech);
  entry.append(summary, body);

  state.traces.push({
    id,
    tMs,
    badgeText,
    badgeCls,
    humanSummary,
    techDetail: techDetail || humanSummary,
    stage: state.stage,
    metrics: captureMetricsSnapshot(),
    entryEl: entry,
  });

  const list = $("traceList");
  list.append(entry);
  list.scrollTop = list.scrollHeight;
  return tMs;
}

function addCallDivider(num) {
  clearEmptyState();
  const row = document.createElement("div");
  row.className = "call-divider";
  row.textContent = t("callDivider", { num });
  $("transcript").append(row);
  scrollTranscript();

  const empty = $("traceEmpty");
  if (empty) empty.remove();
  const tDiv = document.createElement("div");
  tDiv.className = "trace-divider";
  tDiv.textContent = t("traceDivider", { num });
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

  const preview = snippet ? `"${snippet.slice(0, 20)}"` : "";

  if (kind) {
    state.lastTurnMeta.turnKind = kind;
    if (kind === "hesitation") {
      const key = `${callSeq}:${snippet || ""}:${winMs || ""}`;
      setDetector(
        "detHesitation",
        "detHesitationText",
        "active-amber",
        `${preview || "Matched"} ${winMs ? `(${Math.round(winMs)}ms)` : ""}`.trim()
      );
      if (state.hits.lastHesitationKey !== key) {
        state.hits.lastHesitationKey = key;
        state.hits.hesitation++;
        addTrace(
          t("traceHesitationTag"),
          "hesitation",
          t("traceHesitationDesc"),
          `turn_kind=hesitation · ${preview || "Hesitation"} · window=${winMs ? Math.round(winMs) + "ms" : "extended"}`,
          t("mkHesitation"),
          "#f59e0b"
        );
      }
      setFocusChip(
        "chipEou",
        "summaryEou",
        t("focusEouHold", { ms: winMs ? `${Math.round(winMs)}ms` : t("extendedWord") }),
        "amber"
      );
    } else if (kind === "terminal") {
      const key = `${callSeq}:${snippet || ""}:${winMs || ""}`;
      setDetector(
        "detTerminal",
        "detTerminalText",
        "active-emerald",
        `${preview || "Matched"} ${winMs ? `(${Math.round(winMs)}ms)` : ""}`.trim()
      );
      if (state.hits.lastTerminalKey !== key) {
        state.hits.lastTerminalKey = key;
        state.hits.terminal++;
        addTrace(
          t("traceTerminalTag"),
          "terminal",
          t("traceTerminalDesc"),
          `turn_kind=terminal · ${preview || "Farewell"} · window=${winMs ? Math.round(winMs) + "ms" : "tightened"}`,
          t("mkTerminal"),
          "#10b981"
        );
      }
      setFocusChip("chipHangup", "summaryHangup", t("focusHangupFarewell"), "amber");
    }
  }

  state.lastTurnMeta.digitMode = digit;
  if (digit) {
    const key = `${callSeq}:${snippet || ""}`;
    setDetector(
      "detDigit",
      "detDigitText",
      "active-sky",
      winMs ? `Hold ${Math.round(winMs)}ms` : "Active"
    );
    if (state.hits.lastDigitKey !== key) {
      state.hits.lastDigitKey = key;
      state.hits.digit++;
      addTrace(
        t("traceDigitTag"),
        "digit",
        t("traceDigitDesc"),
        `digit_mode=true · ${preview || "Digit sequence"} · window=${winMs ? Math.round(winMs) + "ms" : "extended"}`,
        t("mkDigit"),
        "#38bdf8"
      );
    }
    setFocusChip(
      "chipEou",
      "summaryEou",
      t("focusEouDigit", { ms: winMs ? `${Math.round(winMs)}ms` : t("extendedWord") }),
      "sky"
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
  setBubbleMeta(meta, t("roleUser"), t("tagLiveAsr"), "tag live-asr", true);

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

function updateUserBubbleTags(metaEl, isLive, s1Ms, tMs) {
  metaEl.textContent = "";
  if (!isLive && typeof tMs === "number") {
    const tsTag = document.createElement("span");
    tsTag.className = "tag";
    tsTag.textContent = formatTimelineMs(tMs);
    metaEl.append(tsTag);
  }
  if (isLive) {
    const tag = document.createElement("span");
    tag.className = "tag live-asr";
    tag.textContent = t("tagLiveAsr");
    metaEl.append(tag);
  } else if (typeof s1Ms === "number") {
    const tag = document.createElement("span");
    tag.className = "tag";
    tag.textContent = t("tagS1", { ms: Math.round(s1Ms) });
    metaEl.append(tag);
  }
  if (state.lastTurnMeta.turnKind === "hesitation") {
    const tag = document.createElement("span");
    tag.className = "tag hesitation";
    tag.textContent = t("tagHesitation");
    metaEl.append(tag);
  } else if (state.lastTurnMeta.turnKind === "terminal") {
    const tag = document.createElement("span");
    tag.className = "tag terminal";
    tag.textContent = t("tagTerminal");
    metaEl.append(tag);
  }
  if (state.lastTurnMeta.digitMode) {
    const tag = document.createElement("span");
    tag.className = "tag digit";
    tag.textContent = t("tagDigit");
    metaEl.append(tag);
  }
  if (!isLive && typeof state.lastTurnMeta.eouProb === "number") {
    const tag = document.createElement("span");
    tag.className = "tag";
    tag.textContent = t("tagEouPct", { pct: Math.round(state.lastTurnMeta.eouProb * 100) });
    metaEl.append(tag);
  }
  const role = document.createElement("span");
  role.className = "bubble-role";
  role.textContent = t("roleUser");
  metaEl.append(role);
}

function commitUserBubble(text) {
  clearEmptyState();
  const commitMs = waveform.currentTimelineMs();
  // If we are updating the current unanswered user turn (e.g. after late
  // continuation or late ASR partial finalization), update the existing bubble
  // in-place even when ASR revised earlier words so we never render two bubbles
  // for a single user turn.
  if (!state.liveUserBubble && state.lastCommittedUserBubble) {
    state.lastCommittedUserBubble.row.dataset.text = text;
    state.lastCommittedUserBubble.bubble.textContent = text;
    state.lastCommittedUserBubble.row.classList.remove("live");
    makeBubbleInspectable(state.lastCommittedUserBubble.row, "user", commitMs, state.lastTraceId);
    updateUserBubbleTags(state.lastCommittedUserBubble.meta, false, null, commitMs);
    scrollTranscript();
    return;
  }

  const b = ensureLiveUserBubble();
  b.row.classList.remove("live");
  b.row.dataset.text = text;
  b.bubble.textContent = text;
  makeBubbleInspectable(b.row, "user", commitMs, state.lastTraceId);
  updateUserBubbleTags(b.meta, false, null, commitMs);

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
  setBubbleMeta(meta, t("roleAgent"), t("tagThinking"), "tag agent-live", false);

  const bubble = document.createElement("div");
  bubble.className = "bubble";

  row.append(meta, bubble);
  $("transcript").append(row);
  state.liveAgentBubble = { row, meta, bubble };
  return state.liveAgentBubble;
}

function showLiveAgentStatus(statusText, badgeLabel) {
  const b = ensureLiveAgentBubble();
  setBubbleMeta(b.meta, t("roleAgent"), badgeLabel || t("tagThinking"), "tag agent-live", false);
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
  setBubbleMeta(
    b.meta,
    t("roleAgent"),
    state.agentSpeaking ? t("tagSpeaking") : t("tagGenerating"),
    "tag agent-live",
    false
  );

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
  const tMs = b.row.dataset.tMs ? Number(b.row.dataset.tMs) : waveform.currentTimelineMs();
  const traceId = b.row.dataset.traceId ? Number(b.row.dataset.traceId) : state.lastTraceId;
  b.meta.textContent = "";
  const role = document.createElement("span");
  role.className = "bubble-role";
  role.textContent = t("roleAgent");
  b.meta.append(role);
  const tsTag = document.createElement("span");
  tsTag.className = "tag";
  tsTag.textContent = formatTimelineMs(tMs);
  b.meta.append(tsTag);
  if (extraTag) {
    const tag = document.createElement("span");
    tag.className = "tag " + (extraTag.cls || "");
    tag.textContent = extraTag.label;
    b.meta.append(tag);
  }
  b.bubble.textContent = text;
  makeBubbleInspectable(b.row, "agent", tMs, traceId);
  state.lastCommittedUserBubble = null;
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
      setStage("speaking", t("waveVadStart"));
      setFocusChip("chipEou", "summaryEou", t("focusEouSpeaking"), "emerald");
      setDetector("detVad", "detVadText", "active-emerald", "Speaking");
      setDetector("detHesitation", "detHesitationText", "", t("detNone"));
      setDetector("detTerminal", "detTerminalText", "", t("detNone"));
      setDetector("detDigit", "detDigitText", "", t("detNone"));
      setDetector("detControl", "detControlText", "", "Normal flow");
      addTrace(
        t("traceVadStartTag"),
        "terminal",
        t("traceVadStartDesc"),
        "VADSpeechStart · Silero VAD speech onset",
        t("mkVadStart"),
        "#10b981"
      );
      break;

    case "VADSpeechEnd": {
      state.vadActive = false;
      state.speechEndedAt = performance.now();
      const win = Math.round(state.targetWindowMs || 500);
      setStage("evaluating", t("waveVadEnd", { ms: win }));
      setFocusChip("chipEou", "summaryEou", t("focusEouChecking", { ms: win }), "amber");
      setDetector("detVad", "detVadText", "active-amber", "Silence · Waiting EOU");
      addTrace(
        t("traceVadEndTag"),
        "hesitation",
        t("traceVadEndDesc"),
        `VADSpeechEnd · target_window=${win}ms`,
        t("mkVadEnd"),
        "#f59e0b"
      );
      break;
    }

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
        setStage("listening", t("waveEmptyNoise"));
        setFocusChip("chipEou", "summaryEou", t("focusEouNoise"), "");
        setDetector("detVad", "detVadText", "", "Idle (noise discarded)");
        state.speechEndedAt = 0;
        $("silenceBar").style.width = "0%";
        if (state.liveUserBubble) {
          state.liveUserBubble.row.remove();
          state.liveUserBubble = null;
        }
        state.asrFinals = [];
        state.asrInterim = "";
        addTrace(
          t("traceNoiseTag"),
          "",
          t("traceNoiseDesc"),
          "TurnEvaluated · discarded=empty_transcript",
          null,
          null
        );
        break;
      }
      applyPolicySignals(p, state.asrFinals.concat(state.asrInterim ? [state.asrInterim] : []).join(" ").trim());
      if (typeof p.eou_prob === "number") {
        const pct = Math.max(0, Math.min(100, p.eou_prob * 100));
        const audioPct = typeof p.audio_prob === "number"
          ? Math.max(0, Math.min(100, p.audio_prob * 100))
          : pct;
        const hasTextModel = (typeof p.text_prob === "number" && p.text_prob > 0) ||
          (typeof p.text_infer_ms === "number" && p.text_infer_ms > 0);
        const textPct = typeof p.text_prob === "number"
          ? Math.max(0, Math.min(100, p.text_prob * 100))
          : 0;
        const audioMsStr = typeof p.audio_infer_ms === "number" && p.audio_infer_ms > 0
          ? ` (${Math.round(p.audio_infer_ms)}ms)`
          : (typeof p.infer_ms === "number" && p.infer_ms > 0 && !hasTextModel ? ` (${Math.round(p.infer_ms)}ms)` : "");
        const textMsStr = typeof p.text_infer_ms === "number" && p.text_infer_ms > 0
          ? ` (${Math.round(p.text_infer_ms)}ms)`
          : "";

        state.lastTurnMeta.eouProb = p.eou_prob;
        state.lastTurnMeta.inferMs = p.infer_ms || e.latency_ms || null;
        $("eouBar").style.width = pct.toFixed(1) + "%";
        $("eouVal").textContent = hasTextModel
          ? t("eouGaugeDual", {
              eou: pct.toFixed(1),
              audio: audioPct.toFixed(0),
              text: textPct.toFixed(0),
            })
          : t("eouGaugeAudioOnly", {
              eou: pct.toFixed(1),
              audio: audioPct.toFixed(0),
            });
        updateTechSummary();

        const pHi = typeof state.caps?.p_hi === "number" ? state.caps.p_hi : 0.85;
        const pLo = typeof state.caps?.p_lo === "number" ? state.caps.p_lo : 0.35;
        const likelyDone = p.eou_prob >= pHi;
        const win = Math.round(state.targetWindowMs);
        const pctInt = pct.toFixed(0);
        const verdict = p.eou_prob >= pHi
          ? t("eouVerdictHigh", { pHi: Math.round(pHi * 100) })
          : p.eou_prob <= pLo
            ? t("eouVerdictLow", { pLo: Math.round(pLo * 100) })
            : t("eouVerdictMid", { pLo: Math.round(pLo * 100), pHi: Math.round(pHi * 100) });
        const humanDesc = likelyDone
          ? t("traceEouDoneDesc", { pct: pctInt })
          : t("traceEouWaitDesc", { pct: pctInt, ms: win });
        const techDetail = hasTextModel
          ? t("eouDetailDual", {
              eou: pct.toFixed(1),
              audio: audioPct.toFixed(1),
              audioMs: audioMsStr,
              text: textPct.toFixed(1),
              textMs: textMsStr,
              win,
              verdict,
            })
          : t("eouDetailAudioOnly", {
              eou: pct.toFixed(1),
              audio: audioPct.toFixed(1),
              audioMs: audioMsStr,
              win,
              verdict,
            });
        setFocusChip(
          "chipEou",
          "summaryEou",
          likelyDone ? t("focusEouDone", { pct: pctInt }) : t("focusEouContinue", { pct: pctInt }),
          likelyDone ? "emerald" : "amber"
        );
        if (state.stage === "evaluating") {
          setBrainNarrative(
            likelyDone ? t("brainEouDoneTitle") : t("brainEouContinueTitle"),
            t("brainEouSub", { pct: pct.toFixed(1), ms: win })
          );
        }
        $("waveMarker").textContent = t("waveEouMarker", { pct: pctInt, ms: win });
        addTrace(
          t("traceEouTag"),
          "live-asr",
          humanDesc,
          techDetail,
          `EOU ${pctInt}%`,
          "#22d3ee"
        );
      }
      break;

    case "SpeculationStarted": {
      const probTxt = typeof p.eou_prob === "number" ? ` (eou=${(p.eou_prob * 100).toFixed(0)}%)` : "";
      if (state.stage === "evaluating") {
        setBrainNarrative(t("brainPrefetchTitle"), t("brainPrefetchSub"));
        updateStepper({ eou: "active-amber", think: "active-violet" });
      }
      addTrace(
        t("tracePrefetchTag"),
        "prefetch",
        t("tracePrefetchDesc"),
        `SpeculationStarted${probTxt} · zero-side-effect LLM stream`,
        t("mkPrefetch"),
        "#a78bfa"
      );
      break;
    }

    case "SpeculationPromoted": {
      const saved = typeof p.saved_ms === "number" ? Math.round(p.saved_ms) : null;
      const tMs = addTrace(
        t("tracePromotedTag"),
        "prefetch",
        saved ? t("tracePromotedDescSaved", { ms: saved }) : t("tracePromotedDesc"),
        `SpeculationPromoted · saved_ms=${saved ?? "?"}`,
        t("mkPromoted"),
        "#a78bfa"
      );
      if (saved && saved > 20) {
        addMilestone(t("milestonePromoted", { ms: saved }), "violet", tMs);
      }
      break;
    }

    case "SpeculationCancelled":
      addTrace(
        t("traceCancelPfTag"),
        "",
        t("traceCancelPfDesc"),
        `SpeculationCancelled · reason=${p.reason || "text_changed"}`,
        null,
        null
      );
      break;

    case "TurnCommitted":
      applyPolicySignals(p, "");
      state.speechEndedAt = 0;
      $("silenceBar").style.width = "100%";
      $("silenceBar").style.background = "var(--emerald)";
      if (typeof e.latency_ms === "number") {
        const s1 = Math.round(e.latency_ms);
        const win = Math.round(typeof p.window_ms === "number" ? p.window_ms : (state.targetWindowMs || 500));
        $("silenceVal").textContent = `Committed @ ${s1} ms`;
        $("latS1").textContent = `${s1}ms`;
        const eouStr = typeof p.eou_prob === "number"
          ? ` · EOU ${(p.eou_prob * 100).toFixed(1)}%`
          : (typeof state.lastTurnMeta.eouProb === "number" ? ` · EOU ${(state.lastTurnMeta.eouProb * 100).toFixed(1)}%` : "");
        let kindStr = "";
        if (p.turn_kind === "terminal") kindStr = t("commitKindTerminal");
        else if (p.turn_kind === "hesitation") kindStr = t("commitKindHesitation");
        else if (p.digit_mode) kindStr = t("commitKindDigit");
        const pfStr = p.speculative_hit && typeof p.speculative_saved_ms === "number"
          ? t("commitPfHit", { ms: Math.round(p.speculative_saved_ms) })
          : "";
        const commitMs = addTrace(
          t("traceCommitTag"),
          "terminal",
          t("traceCommitDesc", { ms: s1 }),
          t("commitDetail", { s1, win, eou: eouStr, kind: kindStr, pf: pfStr }),
          t("mkCommit"),
          "#34d399"
        );
        if (state.lastCommittedUserBubble) {
          makeBubbleInspectable(state.lastCommittedUserBubble.row, "user", commitMs, state.lastTraceId);
          updateUserBubbleTags(state.lastCommittedUserBubble.meta, false, e.latency_ms, commitMs);
        }
      }
      state.agentStreamText = "";
      state.agentSpeaking = false;
      state.agentPlayedMs = 0;
      state.agentSpokenIdx = 0;
      setFocusChip("chipEou", "summaryEou", t("focusEouCommitted"), "emerald");
      setStage("thinking", t("waveCommitted"));
      setDetector("detVad", "detVadText", "", "Committed");
      showLiveAgentStatus(t("bubbleThinking"), t("tagThinking"));
      break;

    case "ToolCallStarted": {
      const toolName = p.name || p.tool || "tool";
      setBrainNarrative(t("brainToolTitle", { tool: toolName }), t("brainToolSub"));
      addTrace(
        t("traceToolTag"),
        "prefetch",
        t("traceToolDesc", { tool: toolName }),
        `ToolCallStarted · tool=${toolName}`,
        t("mkTool"),
        "#a78bfa"
      );
      break;
    }

    case "LLMFirstToken":
      if (typeof e.latency_ms === "number") {
        $("latS4").textContent = `${Math.round(e.latency_ms)}ms`;
      }
      showLiveAgentStatus(t("bubbleGenerating"), t("tagGenerating"));
      $("waveMarker").textContent = t("waveLlmFirst", { ms: Math.round(e.latency_ms || 0) });
      break;

    case "TTSFirstAudio": {
      state.agentSpeaking = true;
      state.agentPlayedMs = 0;
      transport.onAgentSpeakingStart(e.gen_id);
      const bargeOn = state.caps && state.caps.barge_in && state.caps.barge_in !== "disabled";
      setStage("agent", t("waveTtsFirst", { ms: Math.round(e.latency_ms || 0) }));
      setFocusChip("chipBarge", "summaryBarge", bargeOn ? t("focusBargeArmed") : t("focusBargeHalfDuplex"), "sky");
      setDetector(
        "detVad",
        "detVadText",
        "active-sky",
        bargeOn ? "Barge-in armed" : "Mic muted (Agent TTS)"
      );
      if (state.agentStreamText) {
        renderAgentBubble();
      } else {
        showLiveAgentStatus(t("bubbleSpeaking"), t("tagSpeaking"));
      }
      if (typeof p.s1_endpoint_ms === "number") $("latS1").textContent = `${Math.round(p.s1_endpoint_ms)}ms`;
      if (typeof p.s4_generate_ms === "number") $("latS4").textContent = `${Math.round(p.s4_generate_ms)}ms`;
      if (typeof p.s5_tts_ttfb_ms === "number") $("latS5").textContent = `${Math.round(p.s5_tts_ttfb_ms)}ms`;
      if (typeof e.latency_ms === "number") {
        lastAgentE2EMs = Math.round(e.latency_ms);
        $("latE2E").textContent = `${lastAgentE2EMs}ms`;
      }
      const ttsMs = addTrace(
        t("traceTtsFirstTag"),
        "agent-live",
        t("traceTtsFirstDesc", { ms: Math.round(e.latency_ms || 0) }),
        `TTSFirstAudio · E2E=${Math.round(e.latency_ms || 0)}ms · S4=${typeof p.s4_generate_ms === "number" ? Math.round(p.s4_generate_ms) + "ms" : "?"} · S5=${typeof p.s5_tts_ttfb_ms === "number" ? Math.round(p.s5_tts_ttfb_ms) + "ms" : "?"}`,
        t("mkTtsFirst"),
        "#38bdf8"
      );
      if (state.liveAgentBubble) {
        state.liveAgentBubble.row.dataset.tMs = String(ttsMs);
        state.liveAgentBubble.row.dataset.traceId = String(state.lastTraceId);
      }
      updateTechSummary();
      break;
    }

    case "InterruptPending": {
      setStage("barge_pending", t("waveBargePending"));
      setFocusChip("chipBarge", "summaryBarge", t("focusBargePending"), "amber");
      setDetector("detControl", "detControlText", "active-amber", "Barge-in pending (ducking)");
      const tMs = addTrace(
        t("traceBargePendingTag"),
        "hesitation",
        t("traceBargePendingDesc"),
        t("bargePendingDetail"),
        t("mkBargePending"),
        "#fb7185"
      );
      addMilestone(t("milestoneBargePending"), "amber", tMs);
      break;
    }

    case "BackchannelFiltered": {
      setStage("agent", t("waveBcFiltered"));
      setFocusChip("chipBarge", "summaryBarge", t("focusBargeBc"), "emerald");
      setDetector("detControl", "detControlText", "active-emerald", `Backchannel resumed (${p.reason || "backchannel"})`);
      const snippet = p.text || t("bcFallbackWord");
      const bcDetail = p.reason === "no_text_timeout"
        ? t("bargeResumeNoText")
        : t("bargeResumeBc", { text: snippet });
      const tMs = addTrace(
        t("traceBcTag"),
        "terminal",
        t("traceBcDesc", { text: snippet }),
        bcDetail,
        t("mkBc"),
        "#10b981"
      );
      addMilestone(t("milestoneBc", { text: snippet }), "emerald", tMs);
      break;
    }

    case "EchoSuspected":
      setFocusChip("chipBarge", "summaryBarge", t("focusBargeEcho"), "sky");
      setDetector("detControl", "detControlText", "active-sky", "Echo suspected · Ignored");
      addTrace(
        t("traceEchoTag"),
        "digit",
        t("traceEchoDesc"),
        `EchoSuspected · corr=${typeof p.corr === "number" ? p.corr.toFixed(2) : "?"}`,
        t("mkEcho"),
        "#38bdf8"
      );
      break;

    case "UserInterrupted": {
      setStage(
        "speaking",
        t("waveInterrupted"),
        t("brainInterruptedTitle"),
        t("brainInterruptedSub"),
        { listen: "active-emerald", control: "active-rose" }
      );
      setFocusChip("chipBarge", "summaryBarge", t("focusBargeInterrupted"), "rose");
      setDetector("detControl", "detControlText", "active-rose", `User barge-in (${p.reason || "interrupt"})`);
      const detectMs = typeof p.barge_detect_ms === "number"
        ? Math.round(p.barge_detect_ms)
        : (typeof p.time_to_stop_ms === "number" ? Math.round(p.time_to_stop_ms) : null);
      const stop = detectMs !== null ? t("stopSuffix", { ms: detectMs }) : "";
      const reasonKey = p.reason || "interrupt";
      const reasonText = reasonKey === "d_long"
        ? t("bargeReasonDLong")
        : reasonKey === "escape_keyword"
          ? t("bargeReasonEscape")
          : reasonKey === "classifier_interrupt"
            ? t("bargeReasonClassifier")
            : t("bargeReasonDefault", { reason: reasonKey });
      const textSuffix = p.text ? `（「${p.text}」）` : "";
      const tMs = addTrace(
        t("traceInterruptedTag"),
        "hangup",
        t("traceInterruptedDesc", { stop }),
        t("bargeInterruptedDetail", { reason: reasonText, text: textSuffix, ms: detectMs ?? "?" }),
        t("mkInterrupted"),
        "#f43f5e"
      );
      addMilestone(t("milestoneInterrupted", { stop }), "rose", tMs);
      break;
    }

    case "TTSCompleted":
      state.agentSpeaking = false;
      transport.onAgentSpeakingStop();
      pendingEndCall = Boolean(p.end_call);
      if (pendingEndCall) {
        setFocusChip("chipHangup", "summaryHangup", t("focusHangupPending"), "rose");
        setDetector("detControl", "detControlText", "active-rose", "Farewell [[END_CALL]] · Hanging up");
        setStage(
          "listening",
          t("waveFarewellEnd"),
          t("brainFarewellTitle"),
          t("brainFarewellSub"),
          { control: "active-rose" }
        );
        const tMs = addTrace(
          t("traceFarewellTag"),
          "hangup",
          t("traceFarewellDesc"),
          "TTSCompleted · end_call=true ([[END_CALL]])",
          t("mkFarewell"),
          "#f43f5e"
        );
        addMilestone(t("milestoneFarewell"), "rose", tMs);
      } else {
        setFocusChip("chipBarge", "summaryBarge", t("focusBargeWait"), "");
        setStage("listening", t("waveListening"));
      }
      setDetector("detVad", "detVadText", "", "Listening");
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
        setStage("speaking", t("waveLateCont"), t("brainLateContTitle"), t("brainLateContSub"));
        setFocusChip("chipEou", "summaryEou", t("focusEouLateCont"), "amber");
        setDetector("detControl", "detControlText", "active-amber", `Late continuation (${p.stage || "thinking"})`);
        const tMs = addTrace(
          t("traceLateContTag"),
          "hesitation",
          t("traceLateContDesc"),
          `TTSCancelled · reason=late_continuation · stage=${p.stage || "thinking"}`,
          t("mkLateCont"),
          "#fbbf24"
        );
        addMilestone(t("milestoneLateCont"), "amber", tMs);
      } else if (p.reason === "late_partial_final") {
        removeLiveAgentStatus();
        reopenUserBubbleForContinuation();
        setStage("evaluating", t("waveLateCont"));
        setFocusChip("chipEou", "summaryEou", t("focusEouLateCont"), "amber");
        setDetector("detControl", "detControlText", "active-amber", `ASR revised (${p.stage || "thinking"})`);
        addTrace(
          t("traceLatePartialTag"),
          "hesitation",
          t("traceLatePartialDesc"),
          t("traceLatePartialDetail", { stage: p.stage || "thinking" }),
          t("mkLateCont"),
          "#fbbf24"
        );
      } else if (p.reason === "user_barge_in") {
        if (state.liveAgentBubble && state.agentStreamText) {
          const spoken = state.agentSpokenIdx > 0 ? state.agentStreamText.slice(0, state.agentSpokenIdx) : state.agentStreamText;
          finalizeAgentMessage(spoken + "…", { label: t("tagInterrupted"), cls: "hangup" });
        } else {
          removeLiveAgentStatus();
        }
        setStage("speaking", t("waveAgentStopped"));
      }
      break;

    case "UserSilenceTimeout":
      setFocusChip("chipHangup", "summaryHangup", t("focusHangupSilence"), "amber");
      setDetector("detControl", "detControlText", "active-amber", "No-speech silence timeout");
      $("waveMarker").textContent = t("waveSilenceTimeout");
      addTrace(
        t("traceSilenceTag"),
        "hesitation",
        t("traceSilenceDesc"),
        "UserSilenceTimeout · no speech detected",
        t("mkSilence"),
        "#f59e0b"
      );
      break;

    case "InferenceDegraded": {
      const comp = p.component || "inference";
      const recoverable = comp === "turn_predictor" || comp === "backchannel_classifier";
      if (recoverable) {
        setDetector("detControl", "detControlText", "active-amber", `Fallback: ${comp}`);
        addTrace(
          t("traceDegradedFallbackTag"),
          "hesitation",
          t("traceDegradedFallbackDesc"),
          `InferenceDegraded · component=${comp} · error=${p.error || "timeout"}`,
          t("mkDegraded"),
          "#f59e0b"
        );
      } else {
        addSystemNotice(`[${comp} degraded: ${p.error || "unknown"}]`);
        setDetector("detControl", "detControlText", "active-rose", `Degraded: ${comp}`);
        addTrace(
          t("traceDegradedErrTag"),
          "hangup",
          t("traceDegradedErrDesc", { comp }),
          `InferenceDegraded · component=${comp} · error=${p.error || "unknown"}`,
          t("mkAlert"),
          "#f43f5e"
        );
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
  updateMultiLangOption();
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
    transport.setMicEnabled(true);
    applyCapabilities(m.capabilities);
    state.live = true;
    callStartedAt = performance.now();
    $("callTimer").textContent = "00:00";
    timerId = setInterval(updateCallTimer, 1000);
    const trLabel = transport.mode === "webrtc" ? t("statusLiveWebRTC") : t("statusLiveWS");
    setStatus(trLabel, "live");
    setStage("listening", t("stageListeningTitle"));
    setFocusChip("chipEou", "summaryEou", t("focusEouIdle"), "");
    setFocusChip("chipBarge", "summaryBarge", t("focusBargeReady"), "");
    setFocusChip("chipHangup", "summaryHangup", t("focusHangupNormal"), "");
    setDetector("detVad", "detVadText", "", `Listening (×${state.hits.vad})`);
    $("stop").disabled = false;
  } else if (m.type === "language") {
    if (m.language) $("lang").value = m.language;
    setStatus(t("statusLiveLang", { lang: m.language }), "live");
  } else if (m.type === "transcript_delta") {
    if (m.role === "agent") {
      appendAgentDelta(m.text);
    }
  } else if (m.type === "transcript") {
    if (m.role === "user") {
      commitUserBubble(m.text);
    } else {
      let tag = null;
      if (pendingEndCall) tag = { label: t("tagAutoHangup"), cls: "hangup" };
      else if (lastAgentE2EMs !== null) tag = { label: t("tagE2e", { ms: lastAgentE2EMs }) };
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
    setStatus(t("statusEndedReason", { reason }));
    const label = reason === "agent_hangup"
      ? t("callEndAgent")
      : reason === "silence_timeout"
        ? t("callEndSilence")
        : t("callEndOther", { reason });
    setFocusChip(
      "chipHangup",
      "summaryHangup",
      reason === "agent_hangup" ? t("focusHangupAuto") : t("focusHangupEnded"),
      "rose"
    );
    setDetector("detControl", "detControlText", "active-rose", `${label} (${reason})`);
    addTrace(t("traceCallEndTag"), "hangup", label, `call_end · reason=${reason}`, t("mkCallEnd"), "#f43f5e");
    addSystemNotice(label);
  } else if (m.type === "error") {
    setStatus(t("statusError"), "error");
    addSystemNotice(m.message || t("errUnknown"));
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
    setStatus(t("statusFailed", { msg: e.message }), "error");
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
    finalizeAgentMessage(state.agentStreamText, { label: t("tagAborted") });
  } else {
    removeLiveAgentStatus();
  }

  waveform.setFollowLive(false);
  setStage("idle", t("waveEndedHint"), t("brainEndedTitle"), t("brainEndedSub"));
  $("start").disabled = false;
  $("stop").disabled = true;
  if ($("transport")) $("transport").disabled = false;
}

function stop(userInitiated = true) {
  if (userInitiated) {
    transport.close(true);
  }
  cleanup();
  if (userInitiated || $("brandDot").classList.contains("live")) {
    setStatus(t("statusCallEnded"));
  }
}

$("start").onclick = start;
$("stop").onclick = () => stop(true);
if ($("transport")) {
  $("transport").onchange = updateTransportHint;
}
$("lang").onchange = () => {
  if (transport.sendControl({ type: "set_language", language: $("lang").value })) {
    setStatus(t("statusSwitchingLang"), "live");
  }
};
if ($("uiLangToggle")) {
  $("uiLangToggle").onclick = () => {
    setUiLang(getUiLang() === "en" ? "zh" : "en");
    applyUiLanguage();
  };
}

applyUiLanguage();
