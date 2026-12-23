import { WaveformMonitor, formatTimelineMs } from "./waveform.js";
import { ArchGraph } from "./arch-graph.js";
import { buildInspectorModel, renderHeroCard, resolveAutoTheme } from "./inspector.js";
import { CallTransport } from "./transport.js";
import { t, getUiLang, setUiLang } from "./i18n.js";

const $ = (id) => document.getElementById(id);
const tokenParam = new URLSearchParams(location.search).get("token");
if (tokenParam === null && location.hash === "#token") $("tokenWrap").hidden = false;

const THEME_STORAGE_KEY = "voxflow_ui_theme";

let timerId = 0;
let callStartedAt = 0;
let callSeq = 0;
let lastAgentE2EMs = null;
let pendingEndCall = false;

// ---- Theme State (Auto by local clock 07:00-19:00 / Light / Dark) ----
function loadThemeMode() {
  try {
    const saved = localStorage.getItem(THEME_STORAGE_KEY);
    if (saved === "auto" || saved === "light" || saved === "dark") return saved;
  } catch {
    // Ignore storage errors in restricted contexts.
  }
  return "auto";
}

let themeMode = loadThemeMode();

function applyTheme() {
  const effective = themeMode === "auto" ? resolveAutoTheme() : themeMode;
  document.documentElement.dataset.theme = effective;
  const group = $("themeToggle");
  if (group) {
    group.querySelectorAll(".theme-opt").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.themeMode === themeMode);
    });
  }
}

function setThemeMode(mode) {
  if (mode !== "auto" && mode !== "light" && mode !== "dark") return;
  themeMode = mode;
  try {
    localStorage.setItem(THEME_STORAGE_KEY, mode);
  } catch {
    // Ignore storage errors.
  }
  applyTheme();
}

// ---- Live session UI state ----
const state = {
  live: false,
  stage: "idle", // idle | listening | speaking | evaluating | barge_pending | thinking | agent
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
  },
  eventCount: 0,
  bubbles: [], // { row, role, tMs }
  selectedBubbleRow: null,
  inspectorOpen: false,
  focusedNodeId: null,
  lastInspectorSig: "",
  replay: {
    playing: false,
    speed: 1,
    cursorMs: 0,
    lastFramePerf: 0,
    rafId: 0,
  },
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
  getSnapshot: () => ({
    live: state.live,
    stage: state.stage,
    speechEndedAt: state.speechEndedAt,
    targetWindowMs: state.targetWindowMs,
    callStartedAt,
    micAnalyser: transport.micAnalyser,
    agentAnalyser: transport.agentAnalyser,
  }),
  onSelectTime: (tMs) => {
    stopReplay();
    inspectTimelineAt(tMs, { jumpWave: false, focusBubble: true });
  },
});
waveform.start();

// ---- Stage, HUD & Overlay Pipeline Inspector Synchronization ----
const STAGE_BADGE_KEYS = {
  idle: "stageIdleBadge",
  listening: "stageListeningBadge",
  speaking: "stageSpeakingBadge",
  evaluating: "stageEvaluatingBadge",
  barge_pending: "stageBargeBadge",
  thinking: "stageThinkingBadge",
  agent: "stageAgentBadge",
};

const archGraph = new ArchGraph({
  container: $("archSvgHost"),
  getLiveTimeMs: () => waveform.currentTimelineMs(),
  getSnapshot: () => ({
    live: state.live,
    stage: state.stage,
    caps: state.caps,
  }),
  onHudUpdate: updateHudFromGraph,
  onNodeClick: (nodeId) => {
    setInspectorOpen(true, nodeId);
  },
});
archGraph.start();

function setInspectorOpen(open, nodeId = null) {
  state.inspectorOpen = Boolean(open);
  if (open && nodeId) {
    state.focusedNodeId = nodeId;
  } else if (!open) {
    state.focusedNodeId = null;
  }
  state.lastInspectorSig = "";
  archGraph.setFocusedNode(state.inspectorOpen ? state.focusedNodeId : null);

  const sheet = $("inspectorSheet");
  if (sheet) sheet.classList.toggle("collapsed", !state.inspectorOpen);
  const toggleBtn = $("inspectorToggleBtn");
  if (toggleBtn) {
    toggleBtn.classList.toggle("open", state.inspectorOpen);
    toggleBtn.setAttribute("aria-expanded", String(state.inspectorOpen));
  }
  const arrow = $("inspectorArrow");
  if (arrow) arrow.textContent = state.inspectorOpen ? "▾" : "▴";
  archGraph.renderNow();
}

function renderInspectorPanels(derived, tMs) {
  const lang = getUiLang();
  const sig = `${derived.stage}|${derived.lastEvent?.tMs ?? -1}|${Math.round(tMs / 120)}|${state.inspectorOpen}|${state.focusedNodeId ?? ""}|${lang}`;
  if (sig === state.lastInspectorSig) return;
  state.lastInspectorSig = sig;

  const { chips, modules, hero } = buildInspectorModel(derived, tMs, state.caps, lang);

  const strip = $("hudMicroStrip");
  if (strip) {
    strip.hidden = chips.length === 0;
    strip.textContent = "";
    for (const ch of chips) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `micro-chip tone-${ch.tone}`;
      const codeEl = document.createElement("b");
      codeEl.textContent = ch.code;
      const valEl = document.createElement("span");
      valEl.className = "m-val";
      valEl.textContent = ch.text;
      btn.append(codeEl, valEl);
      btn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        setInspectorOpen(true, ch.nodeId);
      });
      strip.appendChild(btn);
    }
  }

  const tsPill = $("inspectorTsPill");
  if (tsPill) tsPill.textContent = formatTimelineMs(tMs);

  if (!state.inspectorOpen) return;

  renderHeroCard($("heroDecisionHost"), hero);

  const grid = $("moduleGrid");
  if (grid) {
    grid.textContent = "";
    for (const m of modules) {
      const card = document.createElement("div");
      card.className = "mod-card" + (state.focusedNodeId === m.nodeId ? " highlighted" : "");
      const head = document.createElement("div");
      head.className = "mod-card-head";
      const codeEl = document.createElement("span");
      codeEl.className = "mod-code";
      codeEl.textContent = m.code;
      const nameEl = document.createElement("span");
      nameEl.className = "mod-name";
      nameEl.textContent = m.name;
      const metricEl = document.createElement("span");
      metricEl.className = "mod-metric";
      metricEl.textContent = m.metric;
      head.append(codeEl, nameEl, metricEl);

      const descEl = document.createElement("div");
      descEl.className = "mod-desc";
      descEl.textContent = m.desc;

      card.append(head, descEl);
      card.addEventListener("click", () => {
        setInspectorOpen(true, m.nodeId);
      });
      grid.appendChild(card);
    }
  }
}

function updateHudFromGraph(derived, tMs, isInspecting) {
  const stage = derived.stage || "idle";
  const archCard = $("archCard");
  if (archCard && archCard.dataset.stage !== stage) {
    archCard.dataset.stage = stage;
  }

  const badge = $("stageBadge");
  if (badge) {
    badge.dataset.stage = stage;
    badge.textContent = isInspecting
      ? t("inspectBadge", { ts: formatTimelineMs(tMs) })
      : t(STAGE_BADGE_KEYS[stage] || "stageIdleBadge");
  }

  const lat = derived.turnLat;
  $("latS1").textContent = lat.s1 !== null ? `${lat.s1}ms` : "—";
  $("latS4").textContent = lat.s4 !== null ? `${lat.s4}ms` : "—";
  $("latS5").textContent = lat.s5 !== null ? `${lat.s5}ms` : "—";
  $("latE2E").textContent = lat.e2e !== null ? `${lat.e2e}ms` : "—";

  $("hudTime").textContent = formatTimelineMs(tMs);
  const ev = derived.lastEvent;
  const hudTag = $("hudTag");
  const hudText = $("hudText");
  if (ev && ev.summary) {
    hudTag.className = "tag " + (ev.badgeCls || "");
    hudTag.textContent = ev.badgeText || ev.type;
    hudText.textContent = ev.summary;
  } else if (!state.live && callSeq > 0) {
    hudTag.className = "tag";
    hudTag.textContent = t("stageIdleBadge");
    hudText.textContent = t("hudEnded");
  } else {
    hudTag.className = "tag";
    hudTag.textContent = t(STAGE_BADGE_KEYS[stage] || "stageIdleBadge");
    hudText.textContent = t("hudIdle");
  }

  renderInspectorPanels(derived, tMs);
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
  if (state.caps?.asr?.startsWith("gladia/")) multiOpt.textContent = t("langMultiGladia");
  else if (state.caps?.asr?.startsWith("deepgram/")) multiOpt.textContent = t("langMultiDeepgram");
  else multiOpt.textContent = t("langMulti");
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

  state.lastInspectorSig = "";
  updateTransportHint();
  updateMultiLangOption();
  updateReplayButtonUI();
  archGraph.setLanguage(lang);

  if (!state.live && callSeq === 0) {
    setStatus(t("statusIdle"));
    $("waveMarker").textContent = t("waveWaiting");
  } else if (!state.live && callSeq > 0) {
    $("waveMarker").textContent = t("waveEndedHint");
  }
}

function setStatus(text, mode) {
  $("status").textContent = text;
  const dot = $("brandDot");
  dot.classList.remove("live", "error");
  if (mode === "live") dot.classList.add("live");
  else if (mode === "error") dot.classList.add("error");
}

function setStage(stage, markerText) {
  state.stage = stage;
  if (markerText) $("waveMarker").textContent = markerText;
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

// ---- Cross-Navigation & Replay Engine (0.5x / 1x) ----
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
    if (scroll) scrollChildIntoContainer($("transcript"), row);
  }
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

function inspectTimelineAt(tMs, { bubbleRow = null, jumpWave = false, focusBubble = false } = {}) {
  if (typeof tMs !== "number" || Number.isNaN(tMs)) return;
  state.replay.cursorMs = tMs;
  if (jumpWave) waveform.jumpTo(tMs);
  else waveform.setSelectedTime(tMs);

  archGraph.setInspectTime(tMs);

  if (bubbleRow) {
    setSelectedBubble(bubbleRow, false);
  } else if (focusBubble) {
    const matched = findBubbleForTime(tMs);
    setSelectedBubble(matched ? matched.row : null, Boolean(matched));
  }
}

function stepDecisionEvent(dir) {
  const evs = archGraph.events;
  if (!evs.length || state.live) return;
  stopReplay();
  const cur = state.replay.cursorMs;
  let target = null;
  if (dir < 0) {
    for (let i = evs.length - 1; i >= 0; i--) {
      if (evs[i].tMs < cur - 80) {
        target = evs[i].tMs;
        break;
      }
    }
    if (target === null) target = 0;
  } else {
    for (let i = 0; i < evs.length; i++) {
      if (evs[i].tMs > cur + 80) {
        target = evs[i].tMs;
        break;
      }
    }
    if (target === null) target = waveform.getTotalDurationMs();
  }
  inspectTimelineAt(target, { jumpWave: true, focusBubble: true });
}

function updateReplayButtonUI() {
  const total = waveform.getTotalDurationMs();
  const canReplay = !state.live && total > 0;
  $("replayPlay").disabled = !canReplay;
  $("replaySpeed").disabled = !canReplay;
  if ($("prevEventBtn")) $("prevEventBtn").disabled = !canReplay || archGraph.events.length === 0;
  if ($("nextEventBtn")) $("nextEventBtn").disabled = !canReplay || archGraph.events.length === 0;
  $("replayPlay").classList.toggle("playing", state.replay.playing);
  $("replayIcon").textContent = state.replay.playing ? "⏸" : "▶";
  $("replayLabel").textContent = state.replay.playing ? t("btnPause") : t("btnPlay");
  $("replaySpeed").textContent = state.replay.speed === 0.5 ? "0.5×" : "1×";
  $("replaySpeed").classList.toggle("slow", state.replay.speed === 0.5);
}

function stopReplay() {
  state.replay.playing = false;
  if (state.replay.rafId) {
    cancelAnimationFrame(state.replay.rafId);
    state.replay.rafId = 0;
  }
  updateReplayButtonUI();
}

function toggleReplay() {
  const total = waveform.getTotalDurationMs();
  if (state.live || total <= 0) return;
  if (state.replay.playing) {
    stopReplay();
    return;
  }
  if (state.replay.cursorMs >= total - 80 || state.replay.cursorMs <= 0) {
    state.replay.cursorMs = 0;
  }
  state.replay.playing = true;
  state.replay.lastFramePerf = performance.now();
  updateReplayButtonUI();

  const step = (nowPerf) => {
    if (!state.replay.playing) return;
    const dt = Math.min(100, Math.max(0, nowPerf - state.replay.lastFramePerf));
    state.replay.lastFramePerf = nowPerf;
    const nextMs = state.replay.cursorMs + dt * state.replay.speed;
    const maxMs = waveform.getTotalDurationMs();
    if (nextMs >= maxMs) {
      state.replay.cursorMs = maxMs;
      waveform.setPlaybackTime(maxMs);
      archGraph.setInspectTime(maxMs);
      stopReplay();
      return;
    }
    state.replay.cursorMs = nextMs;
    waveform.setPlaybackTime(nextMs);
    archGraph.setInspectTime(nextMs);
    const matched = findBubbleForTime(nextMs);
    if (matched && matched.row !== state.selectedBubbleRow) {
      setSelectedBubble(matched.row, true);
    }
    state.replay.rafId = requestAnimationFrame(step);
  };
  state.replay.rafId = requestAnimationFrame(step);
}

function makeBubbleInspectable(row, role, tMs) {
  const safeMs = typeof tMs === "number" ? tMs : waveform.currentTimelineMs();
  row.dataset.tMs = String(safeMs);
  row.classList.add("clickable");
  row.title = t("bubbleInspectTitle", { ts: formatTimelineMs(safeMs) });
  row.onclick = () => {
    stopReplay();
    inspectTimelineAt(Number(row.dataset.tMs), { bubbleRow: row, jumpWave: true });
  };
  let rec = state.bubbles.find((b) => b.row === row);
  if (!rec) state.bubbles.push({ row, role, tMs: safeMs });
  else rec.tMs = safeMs;
}

function addMilestone(text, tone, tMs) {
  clearEmptyState();
  const row = document.createElement("div");
  row.className = "milestone-row";
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "milestone-btn" + (tone ? " tone-" + tone : "");
  btn.textContent = text;
  const targetMs = typeof tMs === "number" ? tMs : waveform.currentTimelineMs();
  btn.title = t("jumpWave", { ts: formatTimelineMs(targetMs) });
  btn.onclick = () => {
    stopReplay();
    inspectTimelineAt(targetMs, { jumpWave: true, focusBubble: true });
  };
  row.append(btn);
  $("transcript").append(row);
  scrollTranscript();
}

function addCallDivider(num) {
  clearEmptyState();
  const row = document.createElement("div");
  row.className = "call-divider";
  row.textContent = t("callDivider", { num });
  $("transcript").append(row);
  scrollTranscript();
}

function recordGraphEvent(e, stage, badgeText, badgeCls, summary, markerShort, markerColor) {
  const tMs = markerShort
    ? waveform.recordMarker(markerShort, markerColor, summary)
    : waveform.currentTimelineMs();
  archGraph.recordEvent({
    tMs,
    type: e.type,
    latencyMs: e.latency_ms,
    payload: e.payload || {},
    stage,
    badgeText,
    badgeCls,
    summary,
  });
  return tMs;
}

// ---- Streaming Transcript Rendering ----
function setBubbleMeta(metaEl, roleText, tagText, tagClass, tagFirst) {
  metaEl.textContent = "";
  const role = document.createElement("span");
  role.className = "bubble-role";
  role.textContent = roleText;
  const tag = document.createElement("span");
  tag.className = tagClass;
  tag.textContent = tagText;
  if (tagFirst) metaEl.append(tag, role);
  else metaEl.append(role, tag);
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

function updateUserBubbleTags(metaEl, isLive, s1Ms, tMs) {
  metaEl.textContent = "";
  const addTag = (text, cls = "") => {
    const el = document.createElement("span");
    el.className = cls ? `tag ${cls}` : "tag";
    el.textContent = text;
    metaEl.append(el);
  };
  if (!isLive && typeof tMs === "number") addTag(formatTimelineMs(tMs));
  if (isLive) addTag(t("tagLiveAsr"), "live-asr");
  else if (typeof s1Ms === "number") addTag(t("tagS1", { ms: Math.round(s1Ms) }));
  if (state.lastTurnMeta.turnKind === "hesitation") addTag(t("tagHesitation"), "hesitation");
  else if (state.lastTurnMeta.turnKind === "terminal") addTag(t("tagTerminal"), "terminal");
  if (state.lastTurnMeta.digitMode) addTag(t("tagDigit"), "digit");
  if (!isLive && typeof state.lastTurnMeta.eouProb === "number") {
    addTag(t("tagEouPct", { pct: Math.round(state.lastTurnMeta.eouProb * 100) }));
  }
  const role = document.createElement("span");
  role.className = "bubble-role";
  role.textContent = t("roleUser");
  metaEl.append(role);
}

function renderLiveUserBubble() {
  const textFinal = state.asrFinals.join(" ").trim();
  const textInterim = state.asrInterim.trim();
  if (!textFinal && !textInterim) return;
  const b = ensureLiveUserBubble();
  b.bubble.textContent = "";
  if (textFinal) {
    const sf = document.createElement("span");
    sf.textContent = textFinal + (textInterim ? " " : "");
    b.bubble.append(sf);
  }
  if (textInterim) {
    const si = document.createElement("span");
    si.className = "asr-interim";
    si.textContent = textInterim;
    b.bubble.append(si);
  }
  const cur = document.createElement("span");
  cur.className = "cursor";
  b.bubble.append(cur);
  updateUserBubbleTags(b.meta, true, null);
  scrollTranscript();
}

function commitUserBubble(text) {
  clearEmptyState();
  const commitMs = waveform.currentTimelineMs();
  if (!state.liveUserBubble && state.lastCommittedUserBubble) {
    state.lastCommittedUserBubble.row.dataset.text = text;
    state.lastCommittedUserBubble.bubble.textContent = text;
    state.lastCommittedUserBubble.row.classList.remove("live");
    makeBubbleInspectable(state.lastCommittedUserBubble.row, "user", commitMs);
    updateUserBubbleTags(state.lastCommittedUserBubble.meta, false, null, commitMs);
    scrollTranscript();
    return;
  }
  const b = ensureLiveUserBubble();
  b.row.classList.remove("live");
  b.row.dataset.text = text;
  b.bubble.textContent = text;
  makeBubbleInspectable(b.row, "user", commitMs);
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
  if (!state.agentStreamText) b.bubble.textContent = statusText;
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
    acc += isPause ? 210 : isCJK ? 175 : 58;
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
  setBubbleMeta(b.meta, t("roleAgent"), state.agentSpeaking ? t("tagSpeaking") : t("tagGenerating"), "tag agent-live", false);
  b.bubble.textContent = "";
  if (spokenIdx > 0) {
    const sp = document.createElement("span");
    sp.className = "agent-spoken";
    sp.textContent = text.slice(0, spokenIdx);
    b.bubble.append(sp);
  }
  if (spokenIdx < text.length) {
    const un = document.createElement("span");
    un.className = "agent-unspoken";
    un.textContent = text.slice(spokenIdx);
    b.bubble.append(un);
  }
  const cur = document.createElement("span");
  cur.className = "cursor agent-cursor";
  b.bubble.append(cur);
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
  makeBubbleInspectable(b.row, "agent", tMs);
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
  const lat = typeof e.latency_ms === "number" && e.latency_ms > 0 ? ` [${Math.round(e.latency_ms)}ms]` : "";
  let extra = "";
  if (e.payload?.text) extra = ` "${e.payload.text}"`;
  else if (typeof e.payload?.eou_prob === "number") extra = ` p=${(e.payload.eou_prob * 100).toFixed(1)}%`;
  else if (e.payload?.reason) extra = ` (${e.payload.reason})`;
  d.textContent = `${ms}ms ${e.type || "event"}${lat}${extra}`;
  d.title = JSON.stringify(e);
  const p = $("events");
  p.append(d);
  while (p.childElementCount > 400) p.firstChild.remove();
  p.scrollTop = p.scrollHeight;
}

function updateTurnPolicyMeta(p) {
  if (!p) return;
  if (typeof p.window_ms === "number" && p.window_ms > 0) {
    state.targetWindowMs = p.window_ms;
    state.lastTurnMeta.windowMs = p.window_ms;
  }
  if (p.turn_kind) state.lastTurnMeta.turnKind = p.turn_kind;
  state.lastTurnMeta.digitMode = Boolean(p.digit_mode);
}

function handleTurnEvaluatedEvent(e, p) {
  if (p.discarded === "empty_transcript") {
    setStage("listening", t("waveEmptyNoise"));
    state.speechEndedAt = 0;
    if (state.liveUserBubble) {
      state.liveUserBubble.row.remove();
      state.liveUserBubble = null;
    }
    state.asrFinals = [];
    state.asrInterim = "";
    recordGraphEvent(e, "listening", t("traceNoiseTag"), "", t("traceNoiseDesc"));
    return;
  }
  updateTurnPolicyMeta(p);
  if (typeof p.eou_prob !== "number") return;
  state.lastTurnMeta.eouProb = p.eou_prob;
  const pct = Math.max(0, Math.min(100, p.eou_prob * 100));
  const pHi = typeof state.caps?.p_hi === "number" ? state.caps.p_hi : 0.85;
  const win = Math.round(state.targetWindowMs);
  const pctInt = pct.toFixed(0);
  const summary = p.eou_prob >= pHi
    ? t("traceEouDoneDesc", { pct: pctInt })
    : t("traceEouWaitDesc", { pct: pctInt, ms: win });
  $("waveMarker").textContent = t("waveEouMarker", { pct: pctInt, ms: win });
  recordGraphEvent(e, "evaluating", t("traceEouTag"), "live-asr", summary, `EOU ${pctInt}%`, "#22d3ee");
}

function handleTelemetryEvent(e) {
  appendRawEvent(e);
  const p = e.payload || {};

  switch (e.type) {
    case "VADSpeechStart":
      state.speechEndedAt = 0;
      state.lastTurnMeta = { turnKind: "neutral", digitMode: false, windowMs: state.targetWindowMs, eouProb: null };
      setStage("speaking", t("waveVadStart"));
      recordGraphEvent(e, "speaking", t("traceVadStartTag"), "terminal", t("traceVadStartDesc"), t("mkVadStart"), "#10b981");
      break;

    case "VADSpeechEnd": {
      state.speechEndedAt = performance.now();
      const win = Math.round(state.targetWindowMs || 500);
      setStage("evaluating", t("waveVadEnd", { ms: win }));
      recordGraphEvent(e, "evaluating", t("traceVadEndTag"), "hesitation", t("traceVadEndDesc"), t("mkVadEnd"), "#f59e0b");
      break;
    }

    case "ASRPartial":
      if (typeof p.text === "string" && p.text.trim()) {
        if (!p.during_playback) {
          state.asrInterim = p.text;
          updateTurnPolicyMeta(p);
          renderLiveUserBubble();
        }
        recordGraphEvent(e, state.stage, "ASR", "live-asr", `ASR: "${p.text.slice(0, 36)}"`);
      }
      break;

    case "ASRFinal":
      if (typeof p.text === "string" && p.text.trim()) {
        if (!p.during_playback) {
          state.asrFinals.push(p.text.trim());
          state.asrInterim = "";
          updateTurnPolicyMeta(p);
          renderLiveUserBubble();
        }
        recordGraphEvent(e, state.stage, "ASR Final", "terminal", `ASR: "${p.text.slice(0, 36)}"`);
      }
      break;

    case "TurnEvaluated":
      handleTurnEvaluatedEvent(e, p);
      break;

    case "SpeculationStarted":
      recordGraphEvent(e, state.stage, t("tracePrefetchTag"), "prefetch", t("tracePrefetchDesc"), t("mkPrefetch"), "#a78bfa");
      break;

    case "SpeculationPromoted": {
      const saved = typeof p.saved_ms === "number" ? Math.round(p.saved_ms) : null;
      const desc = saved ? t("tracePromotedDescSaved", { ms: saved }) : t("tracePromotedDesc");
      const tMs = recordGraphEvent(e, state.stage, t("tracePromotedTag"), "prefetch", desc, t("mkPromoted"), "#a78bfa");
      if (saved && saved > 20) addMilestone(t("milestonePromoted", { ms: saved }), "violet", tMs);
      break;
    }

    case "SpeculationCancelled":
      recordGraphEvent(e, state.stage, t("traceCancelPfTag"), "", t("traceCancelPfDesc"));
      break;

    case "TurnCommitted": {
      updateTurnPolicyMeta(p);
      state.speechEndedAt = 0;
      const s1 = typeof e.latency_ms === "number" ? Math.round(e.latency_ms) : 0;
      state.agentStreamText = "";
      state.agentSpeaking = false;
      state.agentPlayedMs = 0;
      state.agentSpokenIdx = 0;
      setStage("thinking", t("waveCommitted"));
      const commitMs = recordGraphEvent(e, "thinking", t("traceCommitTag"), "terminal", t("traceCommitDesc", { ms: s1 }), t("mkCommit"), "#34d399");
      if (state.lastCommittedUserBubble) {
        makeBubbleInspectable(state.lastCommittedUserBubble.row, "user", commitMs);
        updateUserBubbleTags(state.lastCommittedUserBubble.meta, false, e.latency_ms, commitMs);
      }
      showLiveAgentStatus(t("bubbleThinking"), t("tagThinking"));
      break;
    }

    case "ToolCallStarted": {
      const tool = p.name || p.tool || "tool";
      recordGraphEvent(e, "thinking", t("traceToolTag"), "prefetch", t("traceToolDesc", { tool }), t("mkTool"), "#a78bfa");
      break;
    }

    case "LLMFirstToken":
      showLiveAgentStatus(t("bubbleGenerating"), t("tagGenerating"));
      $("waveMarker").textContent = t("waveLlmFirst", { ms: Math.round(e.latency_ms || 0) });
      recordGraphEvent(e, "thinking", "LLM TTFT", "prefetch", t("waveLlmFirst", { ms: Math.round(e.latency_ms || 0) }));
      break;

    case "TTSFirstAudio": {
      state.agentSpeaking = true;
      state.agentPlayedMs = 0;
      transport.onAgentSpeakingStart(e.gen_id);
      if (typeof e.latency_ms === "number") lastAgentE2EMs = Math.round(e.latency_ms);
      setStage("agent", t("waveTtsFirst", { ms: Math.round(e.latency_ms || 0) }));
      if (state.agentStreamText) renderAgentBubble();
      else showLiveAgentStatus(t("bubbleSpeaking"), t("tagSpeaking"));
      const ttsMs = recordGraphEvent(e, "agent", t("traceTtsFirstTag"), "agent-live", t("traceTtsFirstDesc", { ms: Math.round(e.latency_ms || 0) }), t("mkTtsFirst"), "#38bdf8");
      if (state.liveAgentBubble) state.liveAgentBubble.row.dataset.tMs = String(ttsMs);
      break;
    }

    case "InterruptPending": {
      setStage("barge_pending", t("waveBargePending"));
      const tMs = recordGraphEvent(e, "barge_pending", t("traceBargePendingTag"), "hesitation", t("traceBargePendingDesc"), t("mkBargePending"), "#fb7185");
      addMilestone(t("milestoneBargePending"), "amber", tMs);
      break;
    }

    case "BackchannelFiltered": {
      setStage("agent", t("waveBcFiltered"));
      const snippet = p.text || t("bcFallbackWord");
      const tMs = recordGraphEvent(e, "agent", t("traceBcTag"), "terminal", t("traceBcDesc", { text: snippet }), t("mkBc"), "#10b981");
      addMilestone(t("milestoneBc", { text: snippet }), "emerald", tMs);
      break;
    }

    case "EchoSuspected":
      recordGraphEvent(e, state.stage, t("traceEchoTag"), "digit", t("traceEchoDesc"), t("mkEcho"), "#38bdf8");
      break;

    case "UserInterrupted": {
      setStage("speaking", t("waveInterrupted"));
      const detectMs = typeof p.barge_detect_ms === "number"
        ? Math.round(p.barge_detect_ms)
        : (typeof p.time_to_stop_ms === "number" ? Math.round(p.time_to_stop_ms) : null);
      const stopTxt = detectMs !== null ? t("stopSuffix", { ms: detectMs }) : "";
      const tMs = recordGraphEvent(e, "speaking", t("traceInterruptedTag"), "hangup", t("traceInterruptedDesc", { stop: stopTxt }), t("mkInterrupted"), "#f43f5e");
      addMilestone(t("milestoneInterrupted", { stop: stopTxt }), "rose", tMs);
      break;
    }

    case "TTSCompleted":
      state.agentSpeaking = false;
      transport.onAgentSpeakingStop();
      pendingEndCall = Boolean(p.end_call);
      if (pendingEndCall) {
        setStage("listening", t("waveFarewellEnd"));
        const tMs = recordGraphEvent(e, "listening", t("traceFarewellTag"), "hangup", t("traceFarewellDesc"), t("mkFarewell"), "#f43f5e");
        addMilestone(t("milestoneFarewell"), "rose", tMs);
      } else {
        setStage("listening", t("waveListening"));
        recordGraphEvent(e, "listening", "TTS Done", "", t("waveListening"));
      }
      break;

    case "TTSCancelled":
      state.agentSpeaking = false;
      transport.onAgentSpeakingStop();
      if (p.reason === "late_continuation" || p.reason === "late_partial_final") {
        removeLiveAgentStatus();
        reopenUserBubbleForContinuation();
        const nextStage = p.reason === "late_continuation" ? "speaking" : "evaluating";
        setStage(nextStage, t("waveLateCont"));
        const tag = p.reason === "late_continuation" ? t("traceLateContTag") : t("traceLatePartialTag");
        const desc = p.reason === "late_continuation" ? t("traceLateContDesc") : t("traceLatePartialDesc");
        const tMs = recordGraphEvent(e, nextStage, tag, "hesitation", desc, t("mkLateCont"), "#fbbf24");
        if (p.reason === "late_continuation") addMilestone(t("milestoneLateCont"), "amber", tMs);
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
      $("waveMarker").textContent = t("waveSilenceTimeout");
      recordGraphEvent(e, "listening", t("traceSilenceTag"), "hesitation", t("traceSilenceDesc"), t("mkSilence"), "#f59e0b");
      break;

    case "InferenceDegraded": {
      const comp = p.component || "inference";
      const recoverable = comp === "turn_predictor" || comp === "backchannel_classifier";
      if (!recoverable) addSystemNotice(`[${comp} degraded: ${p.error || "unknown"}]`);
      recordGraphEvent(
        e,
        state.stage,
        recoverable ? t("traceDegradedFallbackTag") : t("traceDegradedErrTag"),
        recoverable ? "hesitation" : "hangup",
        recoverable ? t("traceDegradedFallbackDesc") : t("traceDegradedErrDesc", { comp }),
        recoverable ? t("mkDegraded") : t("mkAlert"),
        recoverable ? "#f59e0b" : "#f43f5e"
      );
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
  }
}

function handleServerMessage(m) {
  if (m.type === "ready") {
    if (m.language) $("lang").value = m.language;
    transport.setOutputSampleRate(m.sample_rate);
    transport.setMicEnabled(true);
    applyCapabilities(m.capabilities);
    state.live = true;
    stopReplay();
    archGraph.setInspectTime(null);
    callStartedAt = performance.now();
    $("callTimer").textContent = "00:00";
    timerId = setInterval(updateCallTimer, 1000);
    setStatus(transport.mode === "webrtc" ? t("statusLiveWebRTC") : t("statusLiveWS"), "live");
    setStage("listening", t("stageListeningTitle"));
    $("stop").disabled = false;
    updateReplayButtonUI();
  } else if (m.type === "language") {
    if (m.language) $("lang").value = m.language;
    setStatus(t("statusLiveLang", { lang: m.language }), "live");
  } else if (m.type === "transcript_delta") {
    if (m.role === "agent") appendAgentDelta(m.text);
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
    if (transport.mode === "webrtc" && m.action === "flush") state.agentSpeaking = false;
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
    recordGraphEvent({ type: "CallEnd", payload: { reason } }, "idle", t("traceCallEndTag"), "hangup", label, t("mkCallEnd"), "#f43f5e");
    addSystemNotice(label);
  } else if (m.type === "error") {
    setStatus(t("statusError"), "error");
    addSystemNotice(m.message || t("errUnknown"));
  }
}

// ---- Call Lifecycle (Records preserved until browser refresh) ----
async function start() {
  stopReplay();
  setInspectorOpen(false);
  $("start").disabled = true;
  if ($("transport")) $("transport").disabled = true;
  const mode = $("transport") ? $("transport").value : "webrtc";
  callSeq++;
  if (callSeq > 1) {
    waveform.beginNextCall();
    addCallDivider(callSeq);
  }
  waveform.setFollowLive(true);
  archGraph.setInspectTime(null);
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
  setStage("idle", t("waveEndedHint"));
  const endMs = waveform.getTotalDurationMs();
  if (endMs > 0) {
    state.replay.cursorMs = endMs;
    waveform.setPlaybackTime(endMs);
    archGraph.setInspectTime(endMs);
  }
  $("start").disabled = false;
  $("stop").disabled = true;
  if ($("transport")) $("transport").disabled = false;
  updateReplayButtonUI();
}

function stop(userInitiated = true) {
  transport.close(userInitiated);
  cleanup();
  if (userInitiated || $("brandDot").classList.contains("live")) {
    setStatus(t("statusCallEnded"));
  }
}

// ---- Global Event Bindings ----
$("start").onclick = start;
$("stop").onclick = () => stop(true);
$("replayPlay").onclick = toggleReplay;
$("replaySpeed").onclick = () => {
  state.replay.speed = state.replay.speed === 1 ? 0.5 : 1;
  updateReplayButtonUI();
};
if ($("prevEventBtn")) $("prevEventBtn").onclick = () => stepDecisionEvent(-1);
if ($("nextEventBtn")) $("nextEventBtn").onclick = () => stepDecisionEvent(1);
if ($("transport")) $("transport").onchange = updateTransportHint;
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

if ($("themeToggle")) {
  $("themeToggle").querySelectorAll(".theme-opt").forEach((btn) => {
    btn.addEventListener("click", () => setThemeMode(btn.dataset.themeMode));
  });
}
setInterval(() => {
  if (themeMode === "auto") applyTheme();
}, 60000);
document.addEventListener("visibilitychange", () => {
  if (!document.hidden && themeMode === "auto") applyTheme();
});

if ($("inspectorToggleBtn")) {
  $("inspectorToggleBtn").addEventListener("click", (ev) => {
    ev.stopPropagation();
    setInspectorOpen(!state.inspectorOpen);
  });
}
if ($("inspectorCloseBtn")) {
  $("inspectorCloseBtn").addEventListener("click", () => setInspectorOpen(false));
}

// Click outside the inspector drawer (or press Esc) to dismiss it
document.addEventListener("pointerdown", (ev) => {
  if (!state.inspectorOpen) return;
  const target = ev.target;
  if (
    $("inspectorSheet")?.contains(target) ||
    $("inspectorToggleBtn")?.contains(target) ||
    $("hudMicroStrip")?.contains(target) ||
    (target instanceof Element && target.closest(".arch-node"))
  ) {
    return;
  }
  setInspectorOpen(false);
});

document.addEventListener("keydown", (ev) => {
  if (ev.key === "Escape" && state.inspectorOpen) {
    setInspectorOpen(false);
  } else if (
    ev.code === "Space" &&
    !state.live &&
    waveform.getTotalDurationMs() > 0 &&
    ev.target.tagName !== "BUTTON" &&
    ev.target.tagName !== "INPUT" &&
    ev.target.tagName !== "SELECT"
  ) {
    ev.preventDefault();
    toggleReplay();
  }
});

applyTheme();
applyUiLanguage();
