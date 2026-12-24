// Pure view-model builders for the 2-tier HUD micro-strip, overlay Pipeline
// Inspector drawer, and local-clock theme resolution.

const DAY_START_HOUR = 7;
const NIGHT_START_HOUR = 19;

export function resolveAutoTheme(date = new Date()) {
  const hour = date.getHours();
  return hour >= DAY_START_HOUR && hour < NIGHT_START_HOUR ? "light" : "dark";
}

function fmtPct(v) {
  return typeof v === "number" && !Number.isNaN(v) ? `${Math.round(v * 100)}%` : "—";
}

function fmtMs(v) {
  return typeof v === "number" && !Number.isNaN(v) && v > 0 ? `${Math.round(v)}ms` : "";
}

function buildAcousticItems(snap, stage, tMs, zh, chips, modules) {
  if (stage === "speaking") {
    chips.push({ nodeId: "n02a", code: "02A", tone: "emerald", text: zh ? "VAD 语音活跃" : "VAD Active" });
    modules.push({
      nodeId: "n02a", code: "02A",
      name: zh ? "声学前端 (VAD / EchoGate)" : "Acoustic Frontend",
      metric: "Silero VAD",
      desc: zh
        ? "持续检测到人声活动，静默计时已重置；WebRTC AEC3 回声门控正常运行。"
        : "Active speech detected; silence timer reset with WebRTC AEC3 echo gating active.",
    });
    return;
  }
  if (stage === "evaluating") {
    const elapsed = snap.vad.speechEndMs > 0 ? Math.max(0, Math.round(tMs - snap.vad.speechEndMs)) : 0;
    const tail = fmtMs(snap.vad.vad_tail_ms);
    chips.push({ nodeId: "n02a", code: "02A", tone: "amber", text: zh ? `静默 ${elapsed}ms` : `Silence ${elapsed}ms` });
    modules.push({
      nodeId: "n02a", code: "02A",
      name: zh ? "声学前端 (VAD)" : "Acoustic Frontend",
      metric: tail ? `${elapsed}ms · tail ${tail}` : `${elapsed}ms`,
      desc: zh
        ? `检测到语音结束，已累计静默 ${elapsed}ms，持续驱动 03A 判停窗口倒计时。`
        : `Speech ended; ${elapsed}ms silence elapsed, driving the 03A endpointing clock.`,
    });
    return;
  }
  if (stage === "barge_pending") {
    chips.push({ nodeId: "n02a", code: "02A", tone: "rose", text: zh ? "EchoGate 通过" : "EchoGate Pass" });
    modules.push({
      nodeId: "n02a", code: "02A",
      name: zh ? "声学前端 (EchoGate)" : "EchoGate Frontend",
      metric: zh ? "非回声放行" : "Echo-Clean",
      desc: zh
        ? "SNR 自适应 EchoGate 确认麦克风能量高于回声地板阈值 (-32 dB)，非扬声器回声泄露，放行进入 Stage 1 打断仲裁。"
        : "SNR-adaptive EchoGate confirmed mic energy exceeded -32 dB echo floor; forwarded non-echo speech to Stage 1 barge-in.",
    });
    return;
  }
  modules.push({
    nodeId: "n02a", code: "02A",
    name: zh ? "声学前端 (VAD / EchoGate)" : "Acoustic Frontend",
    metric: stage === "idle" ? (zh ? "待机" : "Idle") : (zh ? "监听中" : "Armed"),
    desc: zh
      ? "实时监测麦克风上行音轨，通过 Silero VAD 与回声门控过滤环境底噪。"
      : "Monitoring uplink mic stream with Silero VAD and echo gating.",
  });
}

function buildAsrItems(snap, zh, chips, modules) {
  if (!snap.asr.text) return;
  const lag = fmtMs(snap.asr.lag_ms);
  const tag = snap.asr.isFinal ? (zh ? "定稿" : "Final") : (zh ? "实时" : "Partial");
  chips.push({
    nodeId: "n02b", code: "02B",
    tone: snap.asr.isFinal ? "emerald" : "cyan",
    text: lag ? `ASR ${tag} ${lag}` : `ASR ${tag}`,
  });
  modules.push({
    nodeId: "n02b", code: "02B",
    name: zh ? "弹性流式 ASR" : "Resilient Streaming ASR",
    metric: lag ? `${tag} · ${lag}` : tag,
    desc: zh
      ? `最新转写：「${snap.asr.text}」，与音文同步屏障配合避免未定稿抢跑。`
      : `Latest transcript: "${snap.asr.text}" · synced with Audio-Text barrier.`,
  });
}

function resolveSemanticModelLabel(modelVersion, zh) {
  const ver = String(modelVersion || "").toLowerCase();
  if (ver.includes("turn-detector")) {
    return { short: "LiveKit", full: zh ? "语义 EOU (LiveKit Turn)" : "Semantic EOU (LiveKit Turn)" };
  }
  return { short: "Granite-97M", full: zh ? "语义 EOU 头 (Granite-97M 双头)" : "Semantic EOU Head (Granite-97M)" };
}

function buildEouItems(snap, caps, zh, chips, modules) {
  const e = snap.eou;
  if (!e || typeof e.eou_prob !== "number") return;

  const pHi = typeof caps?.p_hi === "number" ? caps.p_hi : 0.92;
  const pLo = typeof caps?.p_lo === "number" ? caps.p_lo : 0.60;
  const fPct = Math.round(e.eou_prob * 100);
  const aPct = typeof e.audio_prob === "number" ? Math.round(e.audio_prob * 100) : fPct;
  const hasText = typeof e.text_prob === "number" && (e.text_prob > 0 || e.text_infer_ms > 0);
  const tPct = hasText ? Math.round(e.text_prob * 100) : null;
  const win = Math.round(e.window_ms || caps?.fixed_ms || 750);
  const tone = e.eou_prob >= pHi ? "emerald" : (e.eou_prob <= pLo ? "amber" : "cyan");
  const semModel = resolveSemanticModelLabel(e.model_version, zh);

  const chipTxt = hasText
    ? (zh ? `声 ${aPct}% · 语 ${tPct}% → 终 ${fPct}% → Wait ${win}ms` : `A ${aPct}% · T ${tPct}% → ${fPct}% → W ${win}ms`)
    : (zh ? `声 ${aPct}% (短路) → 终 ${fPct}% → Wait ${win}ms` : `A ${aPct}% (Gated) → ${fPct}% → W ${win}ms`);
  chips.unshift({ nodeId: "n03a", code: "03A", tone, text: chipTxt });

  const aMs = fmtMs(e.audio_infer_ms);
  const tMsStr = fmtMs(e.text_infer_ms);
  if (aMs) chips.push({ nodeId: "n05a", code: "05A", tone: "cyan", text: `SmartTurn ${aMs}` });
  if (hasText && tMsStr) chips.push({ nodeId: "n05b", code: "05B", tone: "cyan", text: `${semModel.short} ${tMsStr}` });

  const verdict = e.eou_prob >= pHi
    ? (zh ? `高于 p_hi(${Math.round(pHi * 100)}%)，收紧至最短窗口` : `Above p_hi (${Math.round(pHi * 100)}%) → shortest window`)
    : e.eou_prob <= pLo
      ? (zh ? `低于 p_lo(${Math.round(pLo * 100)}%)，判定未说完并延长等待` : `Below p_lo (${Math.round(pLo * 100)}%) → extended wait window`)
      : (zh ? `处于 p_lo~p_hi 区间，按概率线性映射等待窗口` : `Between p_lo and p_hi → linear dynamic wait window`);

  modules.push({
    nodeId: "n03a", code: "03A",
    name: zh ? "轮次判停 (EOU 融合决策)" : "Turn Endpointing (EOU)",
    metric: `EOU ${fPct}% · W=${win}ms`,
    desc: zh
      ? `声学 ${aPct}%${hasText ? ` + 语义 ${tPct}% (w=0.45 + 否决保护)` : "（短路门控/未定稿跳过语义）"} → 最终说完概率 ${fPct}% → 映射等待 ${win}ms。${verdict}。`
      : `Acoustic ${aPct}%${hasText ? ` + Semantic ${tPct}% (w=0.45 + veto)` : " (short-circuit gated / partial skip)"} → Final ${fPct}% → Wait ${win}ms. ${verdict}.`,
  });
  modules.push({
    nodeId: "n05a", code: "05A",
    name: zh ? "声学 EOU (Smart Turn v3.2)" : "Acoustic EOU (Smart Turn)",
    metric: aMs ? `${aPct}% · ${aMs}` : `${aPct}%`,
    desc: zh
      ? `通过二进制 UDS 分析末尾 8s 语调韵律，低置信 (≤15%) 直接短路跳过语义模型${e.uds_rtt_ms ? `，UDS 往返 ${Math.round(e.uds_rtt_ms)}ms` : ""}。`
      : `ONNX Whisper log-Mel prosody on trailing 8s PCM via binary UDS with ≤15% short-circuit gate${e.uds_rtt_ms ? ` (${Math.round(e.uds_rtt_ms)}ms RTT)` : ""}.`,
  });
  if (hasText) {
    modules.push({
      nodeId: "n05b", code: "05B",
      name: semModel.full,
      metric: tMsStr ? `${tPct}% · ${tMsStr}` : `${tPct}%`,
      desc: zh
        ? "与 05C 共享单会话 INT8 编码器，评估句法与语义完整度并在高声学概率时保留未说完否决权。"
        : "Shares one INT8 encoder session with 05C; scores semantic completeness and keeps incomplete-turn veto active.",
    });
  }
}

function buildBargeItems(snap, stage, lastEvent, zh, chips, modules) {
  const b = snap.barge;
  const active = b && (
    stage === "barge_pending" ||
    lastEvent?.type === "BackchannelFiltered" ||
    lastEvent?.type === "UserInterrupted" ||
    lastEvent?.type === "EchoSuspected"
  );
  if (!active) return;

  if (b.state === "pending") {
    chips.unshift({ nodeId: "n03b", code: "03B", tone: "rose", text: zh ? "Stage1 Duck 0.02 · 仲裁中" : "Stage1 Duck 0.02 · Verifying" });
    chips.push({ nodeId: "n05c", code: "05C", tone: "rose", text: zh ? "附和词分类中" : "Classifying BC…" });
    modules.push({
      nodeId: "n03b", code: "03B",
      name: zh ? "全双工打断仲裁 (Stage 1)" : "Barge-in Arbiter (Stage 1)",
      metric: "Duck 0.02",
      desc: zh
        ? "检测到有效叠声，先轻柔压低 AI 音量至 0.02 并保持后台生成，等待 Stage 2 分类器确认。"
        : "Overlap detected: soft-ducked AI gain to 0.02 while keeping generation alive pending Stage 2.",
    });
  } else if (b.state === "backchannel") {
    const bcMs = fmtMs(b.bc_infer_ms);
    const conf = typeof b.confidence === "number" ? ` ${Math.round(b.confidence * 100)}%` : "";
    chips.unshift({ nodeId: "n05c", code: "05C", tone: "emerald", text: zh ? `附和词${conf} → 恢复播报` : `BC${conf} → Resume` });
    modules.push({
      nodeId: "n05c", code: "05C",
      name: zh ? "附和词 BC 头 (Granite-97M 双头)" : "Barge-in BC Head (Granite-97M)",
      metric: [conf.trim(), bcMs].filter(Boolean).join(" · ") || "Pass",
      desc: zh
        ? `灰区预过滤后经共享双头 BC 头识别「${b.text || "简短附和"}」为附和词，通知 03B 无缝恢复 AI 播报。`
        : `After gray-zone pre-filtering, shared dual-head BC classified "${b.text || "brief cue"}" as backchannel; resumed AI playback.`,
    });
  } else if (b.state === "interrupted") {
    const stopMs = fmtMs(b.barge_detect_ms);
    chips.unshift({ nodeId: "n03b", code: "03B", tone: "rose", text: zh ? `真打断 → Flush ${stopMs || ""}`.trim() : `Interrupt → Flush ${stopMs || ""}`.trim() });
    modules.push({
      nodeId: "n03b", code: "03B",
      name: zh ? "全双工打断仲裁 (Stage 2)" : "Barge-in Arbiter (Stage 2)",
      metric: stopMs ? `Flush ${stopMs}` : "Flushed",
      desc: zh
        ? `确认真实插话${b.text ? `（「${b.text}」）` : ""}，10ms 淡出清空播控队列${b.played_ms ? `，并按已听 ${(b.played_ms / 1000).toFixed(1)}s 截断对话记忆` : ""}。`
        : `Confirmed real barge-in${b.text ? ` ("${b.text}")` : ""}; 10ms fade-out flush${b.played_ms ? ` and memory truncated at ${(b.played_ms / 1000).toFixed(1)}s` : ""}.`,
    });
  } else if (b.state === "echo") {
    chips.unshift({ nodeId: "n02a", code: "02A", tone: "cyan", text: zh ? "回声门控已拦截" : "Echo Blocked" });
  }
}

function buildGenTtsItems(snap, turnLat, zh, chips, modules) {
  if (snap.prefetch?.status === "hit") {
    const saved = snap.prefetch.saved_ms ? `-${Math.round(snap.prefetch.saved_ms)}ms` : "Hit";
    chips.push({ nodeId: "n04a", code: "04A", tone: "violet", text: zh ? `预取命中 ${saved}` : `Prefetch ${saved}` });
  } else if (snap.prefetch?.status === "running") {
    chips.push({ nodeId: "n04a", code: "04A", tone: "violet", text: zh ? "推测预取中…" : "Prefetching…" });
  }
  if (turnLat.e2e !== null) {
    chips.push({ nodeId: "n04b", code: "04B", tone: "sky", text: `TTS ${turnLat.s5 ?? "—"}ms · E2E ${turnLat.e2e}ms` });
  }
  if (snap.prefetch || turnLat.s4 !== null || snap.tool?.name) {
    modules.push({
      nodeId: "n04a", code: "04A",
      name: zh ? "低延迟生成管线 (LLM / Prefetch)" : "Low-Latency Generation",
      metric: turnLat.s4 !== null ? `TTFT ${turnLat.s4}ms` : (snap.tool?.name ? `Tool: ${snap.tool.name}` : "Prefetch"),
      desc: zh
        ? (snap.prefetch?.status === "hit"
          ? `零副作用推测预取命中（省下约 ${Math.round(snap.prefetch.saved_ms || 0)}ms），支持熔断主备切换与可打断工具回滚。`
          : "流式调用大模型（支持熔断兜底与开场预热），若 AI 开口前用户续说将自动取消并合并。")
        : (snap.prefetch?.status === "hit"
          ? `Speculative prefetch hit (~${Math.round(snap.prefetch.saved_ms || 0)}ms saved) with circuit-breaker failover and interruptible tools.`
          : "Streaming LLM with warm-up, circuit-breaker failover, and automatic merge on late continuation."),
    });
  }
  if (turnLat.s5 !== null || turnLat.e2e !== null) {
    modules.push({
      nodeId: "n04b", code: "04B",
      name: zh ? "语音合成与 20ms Pacer" : "TTS & 20ms Pacer",
      metric: turnLat.s5 !== null ? `TTFB ${turnLat.s5}ms` : `E2E ${turnLat.e2e}ms`,
      desc: zh
        ? "WS 连接池预热 + Cartesia/Deepgram 熔断兜底，按 20ms 时间轮匀速推流并实时响应 Duck / Flush。"
        : "Warmed WS pool with Cartesia/Deepgram failover; 20ms pacing wheel streams audio with instant Duck/Flush.",
    });
  }
}

export function buildInspectorModel(derived, tMs, caps, lang) {
  const zh = lang === "zh";
  const snap = derived.snapshot;
  const chips = [];
  const modules = [];

  if (!snap) return { chips, modules, heroHtml: "" };

  buildAcousticItems(snap, derived.stage, tMs, zh, chips, modules);
  buildAsrItems(snap, zh, chips, modules);
  buildEouItems(snap, caps, zh, chips, modules);
  buildBargeItems(snap, derived.stage, derived.lastEvent, zh, chips, modules);
  buildGenTtsItems(snap, derived.turnLat, zh, chips, modules);

  const hero = buildHeroSpec(derived, tMs, caps, zh);
  return { chips, modules, hero };
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

function appendFormulaRow(parent, boxes) {
  const row = el("div", "hero-formula-row");
  for (let i = 0; i < boxes.length; i++) {
    const b = boxes[i];
    if (i > 0) row.appendChild(el("span", "f-op", b.op || "→"));
    const box = el("span", `f-box ${b.tone}`);
    box.appendChild(el("em", "", b.label));
    box.appendChild(el("strong", "", b.value));
    if (b.sub) box.appendChild(el("em", "", b.sub));
    row.appendChild(box);
  }
  parent.appendChild(row);
}

export function renderHeroCard(host, spec) {
  if (!host) return;
  host.textContent = "";
  if (!spec) return;

  const card = el("div", "hero-decision");
  card.dataset.tone = spec.tone;

  const top = el("div", "hero-top");
  top.appendChild(el("span", "hero-label", spec.title));
  top.appendChild(el("span", "pill", spec.pill));
  card.appendChild(top);

  appendFormulaRow(card, spec.boxes);

  if (spec.eouBar) {
    const { pLoPct, pHiPct, fPct, zh } = spec.eouBar;
    const wrap = el("div", "eou-bar-wrap");
    const track = el("div", "eou-track");
    track.style.setProperty("--p-lo", `${pLoPct}%`);
    track.style.setProperty("--p-hi", `${pHiPct}%`);

    const loThresh = el("div", "eou-thresh");
    loThresh.style.left = `${pLoPct}%`;
    loThresh.title = `p_lo = ${pLoPct}%`;
    const hiThresh = el("div", "eou-thresh");
    hiThresh.style.left = `${pHiPct}%`;
    hiThresh.title = `p_hi = ${pHiPct}%`;
    const marker = el("div", "eou-marker");
    marker.style.left = `${fPct}%`;
    track.append(loThresh, hiThresh, marker);

    const scale = el("div", "eou-scale");
    scale.append(
      el("span", "", `0% (${zh ? "延长等待" : "Extend"})`),
      el("span", "", `p_lo ${pLoPct}%`),
      el("span", "", `p_hi ${pHiPct}%`),
      el("span", "", `100% (${zh ? "最短窗口" : "Fast Commit"})`),
    );
    wrap.append(track, scale);
    card.appendChild(wrap);
  }

  if (spec.wfSegs) {
    const wf = el("div", "wf-bar");
    for (const seg of spec.wfSegs) {
      const s = el("div", "wf-seg");
      s.style.width = `${seg.pct}%`;
      s.style.background = seg.color;
      wf.appendChild(s);
    }
    card.appendChild(wf);
  }

  host.appendChild(card);
}

function buildBargeHeroSpec(b, zh) {
  const isBc = b.state === "backchannel";
  const isInt = b.state === "interrupted";
  const tone = isBc ? "emerald" : "rose";
  const title = isBc
    ? (zh ? "03B · 两阶段打断仲裁 → 附和词放行（恢复播报）" : "03B · Two-Stage Barge-in → Backchannel (Resumed)")
    : isInt
      ? (zh ? "03B · 两阶段打断仲裁 → 确认真实插话（立即刹停）" : "03B · Two-Stage Barge-in → Confirmed Interrupt (Flushed)")
      : (zh ? "03B · 两阶段打断仲裁 → Stage 1 软压低音量验证中" : "03B · Two-Stage Barge-in → Stage 1 Soft Ducking");
  const pill = isInt
    ? (fmtMs(b.barge_detect_ms) ? `Flush ${fmtMs(b.barge_detect_ms)}` : "Flush")
    : isBc
      ? (fmtMs(b.bc_infer_ms) ? `BC ${fmtMs(b.bc_infer_ms)}` : "Resume")
      : "Duck 0.02";
  const clfText = isBc
    ? `${zh ? "附和词" : "BC"} ${fmtPct(b.confidence)}`
    : isInt
      ? `${zh ? "真打断" : "Interrupt"} ${b.confidence ? fmtPct(b.confidence) : (b.reason || "")}`
      : (zh ? "推理中…" : "Running…");
  const actionText = isBc
    ? (zh ? "无缝恢复 AI" : "Resume AI")
    : isInt
      ? (zh ? `10ms 淡出${b.played_ms ? ` · 截断 ${(b.played_ms / 1000).toFixed(1)}s` : ""}` : `10ms Flush${b.played_ms ? ` · Truncate ${(b.played_ms / 1000).toFixed(1)}s` : ""}`)
      : (zh ? "保持生成等待判定" : "Hold & Verify");

  return {
    tone,
    title,
    pill,
    boxes: [
      { tone: "cyan", label: "EchoGate", value: zh ? "通过" : "Pass" },
      { op: "→", tone: "amber", label: zh ? "Stage 1 压低" : "Stage 1 Duck", value: "0.02" },
      { op: "→", tone, label: zh ? "05C BC 头" : "05C BC Head", value: clfText },
      { op: "→", tone, label: zh ? "最终动作" : "Action", value: actionText },
    ],
  };
}

function buildEouHeroSpec(e, snap, tMs, caps, zh) {
  const pHi = typeof caps?.p_hi === "number" ? caps.p_hi : 0.92;
  const pLo = typeof caps?.p_lo === "number" ? caps.p_lo : 0.60;
  const pHiPct = Math.round(pHi * 100);
  const pLoPct = Math.round(pLo * 100);
  const fPct = Math.round(e.eou_prob * 100);
  const aPct = typeof e.audio_prob === "number" ? Math.round(e.audio_prob * 100) : fPct;
  const hasText = typeof e.text_prob === "number" && (e.text_prob > 0 || e.text_infer_ms > 0);
  const tPct = hasText ? Math.round(e.text_prob * 100) : null;
  const win = Math.round(e.window_ms || caps?.fixed_ms || 750);
  const elapsed = snap.vad.speechEndMs > 0 ? Math.min(win, Math.max(0, Math.round(tMs - snap.vad.speechEndMs))) : win;
  const tone = e.eou_prob >= pHi ? "emerald" : (e.eou_prob <= pLo ? "amber" : "cyan");
  const semModel = resolveSemanticModelLabel(e.model_version, zh);
  const modeLabel = e.digit_mode
    ? (zh ? "报号模式延长" : "Digit Mode")
    : e.turn_kind === "hesitation"
      ? (zh ? "犹豫停顿延长" : "Hesitation Hold")
      : e.turn_kind === "terminal"
        ? (zh ? "告别词收紧" : "Farewell Tighten")
        : (zh ? "动态概率映射" : "Dynamic Prob");

  return {
    tone,
    title: zh ? "03A · 轮次判停 (EOU) 概率融合与等待窗口映射" : "03A · EOU Probability Fusion & Wait Window Mapping",
    pill: `${modeLabel}${e.uds_rtt_ms ? ` · UDS ${Math.round(e.uds_rtt_ms)}ms` : ""}`,
    boxes: [
      { tone: "cyan", label: zh ? "声学 EOU (05A)" : "Acoustic (05A)", value: `${aPct}%`, sub: e.audio_infer_ms ? `${Math.round(e.audio_infer_ms)}ms` : "" },
      { op: "+", tone: "cyan", label: `${semModel.short} (05B)`, value: hasText ? `${tPct}%` : (zh ? "短路跳过" : "Gated"), sub: e.text_infer_ms ? `${Math.round(e.text_infer_ms)}ms` : "" },
      { op: "→", tone, label: zh ? "最终说完概率" : "Fused EOU", value: `${fPct}%` },
      { op: "⇒", tone, label: zh ? "映射等待窗口" : "Mapped Wait", value: `${win}ms`, sub: `(${elapsed}/${win})` },
    ],
    eouBar: { pLoPct, pHiPct, fPct, zh },
  };
}

function buildLatencyHeroSpec(turnLat, zh) {
  const s1 = turnLat.s1 || 0;
  const s4 = turnLat.s4 || 0;
  const s5 = turnLat.s5 || 0;
  const total = Math.max(1, turnLat.e2e || (s1 + s4 + s5));
  return {
    tone: "sky",
    title: zh ? "04A / 04B · 端到端响应延迟拆解瀑布 (E2E Breakdown)" : "04A / 04B · End-to-End Latency Waterfall",
    pill: `E2E ${total}ms`,
    boxes: [
      { tone: "emerald", label: `S1 ${zh ? "判停" : "EOU"}`, value: `${s1}ms` },
      { op: "+", tone: "violet", label: "S4 LLM TTFT", value: `${s4}ms` },
      { op: "+", tone: "sky", label: "S5 TTS TTFB", value: `${s5}ms` },
      { op: "=", tone: "sky", label: "E2E", value: `${total}ms` },
    ],
    wfSegs: [
      { pct: ((s1 / total) * 100).toFixed(1), color: "var(--emerald)" },
      { pct: ((s4 / total) * 100).toFixed(1), color: "var(--violet)" },
      { pct: ((s5 / total) * 100).toFixed(1), color: "var(--sky)" },
    ],
  };
}

function buildHeroSpec(derived, tMs, caps, zh) {
  const { stage, turnLat, lastEvent, snapshot: snap } = derived;
  const b = snap?.barge;
  if (b && (stage === "barge_pending" || lastEvent?.type === "BackchannelFiltered" || lastEvent?.type === "UserInterrupted")) {
    return buildBargeHeroSpec(b, zh);
  }
  const e = snap?.eou;
  if (e && typeof e.eou_prob === "number" && (stage === "evaluating" || lastEvent?.type === "TurnCommitted" || lastEvent?.type === "SpeculationStarted" || lastEvent?.type === "SpeculationPromoted")) {
    return buildEouHeroSpec(e, snap, tMs, caps, zh);
  }
  if (turnLat.e2e !== null || turnLat.s4 !== null) {
    return buildLatencyHeroSpec(turnLat, zh);
  }
  return null;
}
