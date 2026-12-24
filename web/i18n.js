// Lightweight EN / ZH-CN UI localization for voxflow browser console.
// Defaults to English ("en"), persisted in localStorage under "voxflow_ui_lang".

const STORAGE_KEY = "voxflow_ui_lang";

export const MESSAGES = {
  en: {
    pageTitle: "voxflow · Full-Duplex Live Voice Console",
    statusIdle: "Idle",
    statusLiveWebRTC: "Live · WebRTC",
    statusLiveWS: "Live · WS",
    statusLiveLang: "Live ({lang})",
    statusSwitchingLang: "Switching language…",
    statusCallEnded: "Call ended",
    statusEndedReason: "Ended ({reason})",
    statusError: "Error",
    statusFailed: "Failed: {msg}",

    btnStart: "Start call",
    btnStop: "Hang up",
    uiLangTitle: "Switch UI language (English / 中文)",

    transportWebRTC: "WebRTC (Opus · AEC3)",
    transportWS: "WebSocket (PCM)",
    transportHintWebRTC: "WebRTC AEC3 active · Speakers or headphones · Preserved until refresh",
    transportHintWS: "WebSocket PCM · Headphones recommended for best AEC · Preserved until refresh",

    langCodeSwitch: "中文 + English (Code-Switch)",
    langMulti: "Auto (Multi)",
    langMultiGladia: "Auto (Multi · Code-Switch)",
    langMultiDeepgram: "Auto (Multi · excl. 中文)",

    themeAuto: "Auto",
    themeLight: "Light",
    themeDark: "Dark",
    archTitle: "Backend Architecture · Live Flow",
    inspectorTitle: "Backend Module Inspector",
    inspectorToggle: "Details",
    inspectorClose: "Close ✕",
    hudIdle: "Start a call to watch real-time backend pipeline orchestration, latency, and barge-in control.",
    hudEnded: "Call ended · Drag the waveform or press Play to replay the backend architecture flow.",
    btnPlay: "Play",
    btnPause: "Pause",
    btnPrevEvent: "◀ Prev",
    btnNextEvent: "Next ▶",
    waveCenterHead: "Center Playhead",
    transcriptTitle: "Live Conversation",
    emptyTitle: "Ready to test full-duplex voice",
    emptyDesc:
      "Click “Start call” to talk naturally. Pause mid-sentence, read numbers, say “uh-huh / okay”, or interrupt anytime.",

    brainCardTitle: "What the Engine Is Doing · Live Brain",
    stepListen: "Listen",
    stepEou: "Turn End",
    stepThink: "Think",
    stepSpeak: "Speak",
    stepControl: "Barge / End",

    focusEouLabel: "Turn-End Check",
    focusBargeLabel: "Barge-in Watch",
    focusHangupLabel: "Hangup Check",
    focusEouIdle: "Waiting for speech",
    focusBargeIdle: "Not speaking",
    focusBargeReady: "Armed",
    focusHangupNormal: "Normal call",

    stageIdleBadge: "IDLE",
    stageIdleTitle: "Waiting for a call",
    stageIdleSub:
      "Start a call to see in plain language whether the engine is listening, checking if you finished speaking, handling an interruption, or preparing to hang up.",

    stageListeningBadge: "LISTENING",
    stageListeningTitle: "Listening quietly — speak anytime",
    stageListeningSub:
      "Microphone is live; acoustic frontend is filtering ambient noise and waiting for voice activity (VAD armed).",

    stageSpeakingBadge: "USER SPEAKING",
    stageSpeakingTitle: "Listening and transcribing live",
    stageSpeakingSub:
      "Transcribing your words in real time (streaming ASR) while tracking voice activity (VAD) without cutting you off mid-breath.",

    stageEvaluatingBadge: "CHECKING TURN END · EOU",
    stageEvaluatingTitle: "You paused — checking if you're done…",
    stageEvaluatingSub:
      "Combining acoustic prosody (Smart Turn) and dual-head semantic completeness (Granite-97M) to pick a dynamic wait window.",

    stageBargeBadge: "CHECKING BARGE-IN",
    stageBargeTitle: "Heard you speak — real interruption or just “uh-huh”?",
    stageBargeSub:
      "Softly ducked AI volume (duck) while keeping generation alive to distinguish backchannels from a true interruption.",

    stageThinkingBadge: "THINKING",
    stageThinkingTitle: "Confirmed you're done — drafting reply",
    stageThinkingSub:
      "Streaming reply from the LLM; if you add a follow-up thought before audio starts, it merges automatically.",

    stageAgentBadge: "AI SPEAKING",
    stageAgentTitle: "AI is speaking (interrupt anytime)",
    stageAgentSub:
      "Streaming audio smoothly (20ms Pacer) while EchoGate monitors for real user barge-in without echo triggers.",

    waveTitle: "Live Acoustic Monitor",
    waveWaiting: "Waiting for audio",
    waveUserMic: "Your Mic",
    waveAgentTts: "AI Voice (TTS)",
    waveScrubHint: "Click waveform or drag slider to inspect",

    storyTitle: "Call Process · Engine Decision Storyline",
    storyEmpty:
      "Every decision (turn-end check, speculative prefetch, backchannel vs. barge-in, auto-hangup) will appear here. Click any entry to expand technical details and jump to the waveform.",
    jumpWave: "Jump {ts}",

    techDrawerTitle: "Technical Metrics & Detectors (EOU / VAD / Latency)",
    techSubHint: "Point-in-time metrics · Syncs when clicking transcript, waveform, or storyline",
    meterSilenceLabel: "Endpoint Silence Wait",
    meterEouLabel: "EOU Probability (Hybrid Acoustic + Semantic)",
    detVadName: "VAD Voice Activity",
    detHesitationName: "Hesitation Cues",
    detTerminalName: "Farewell Cues",
    detDigitName: "Digit Dictation",
    detControlName: "Session Control · Barge-in / Continuation / Hangup",
    latS1: "S1 EOU",
    latS4: "S4 LLM",
    latS5: "S5 TTS",
    latE2E: "E2E",
    rawDrawerTitle: "Raw Timeline Events",

    roleUser: "You",
    roleAgent: "AI Agent",
    tagLiveAsr: "LIVE ASR",
    tagS1: "EOU {ms}ms",
    tagHesitation: "Pause Hold",
    tagTerminal: "Farewell",
    tagDigit: "Digits",
    tagEouPct: "Done {pct}%",
    tagThinking: "THINKING",
    tagGenerating: "GENERATING",
    tagSpeaking: "SPEAKING",
    tagInterrupted: "Interrupted",
    tagAutoHangup: "Auto Hangup",
    tagE2e: "E2E {ms}ms",
    tagAborted: "Ended",
    bubbleThinking: "Thinking…",
    bubbleGenerating: "Generating reply…",
    bubbleSpeaking: "Speaking…",
    callDivider: "Call #{num}",
    traceDivider: "── Call #{num} ──",

    // Dynamic narratives & traces
    waveVadStart: "Detected user speaking",
    focusEouSpeaking: "Speaking",
    traceVadStartTag: "Speech",
    traceVadStartDesc: "Detected your voice — live transcription started",
    mkVadStart: "Voice+",

    waveVadEnd: "Pause detected · checking turn end ({ms}ms)",
    focusEouChecking: "Checking ({ms}ms)",
    traceVadEndTag: "Turn Check",
    traceVadEndDesc: "You paused — checking whether you finished speaking",
    mkVadEnd: "Pause",

    waveEmptyNoise: "Filtered brief ambient noise",
    focusEouNoise: "Noise ignored",
    traceNoiseTag: "Noise",
    traceNoiseDesc: "Brief sound with no valid words — ignored automatically",

    focusEouDone: "Likely done {pct}%",
    focusEouContinue: "May continue {pct}%",
    brainEouDoneTitle: "Likely finished speaking — ready to reply",
    brainEouContinueTitle: "Sounds like a mid-sentence pause — waiting a bit longer…",
    brainEouSub: "Acoustic + semantic turn-end confidence {pct}%, dynamic wait window {ms}ms (EOU).",
    waveEouMarker: "Done {pct}% · wait {ms}ms",
    traceEouTag: "EOU Score",
    traceEouDoneDesc: "Models think you're likely done ({pct}% confidence) — preparing reply",
    traceEouWaitDesc: "Sounds like you're still thinking ({pct}%) — waiting {ms}ms",
    eouDetailDual: "Fused {eou}% · Acoustic {audio}%{audioMs} · Semantic {text}%{textMs} · W={win}ms · {verdict}",
    eouDetailAudioOnly: "Fused {eou}% · Acoustic {audio}%{audioMs} · Semantic skipped · W={win}ms · {verdict}",
    eouVerdictHigh: "Above p_hi ({pHi}%) → shortened window, ready to commit once silence reaches W",
    eouVerdictMid: "Between p_lo ({pLo}%) and p_hi ({pHi}%) → dynamic linear window, waiting for silence",
    eouVerdictLow: "Below p_lo ({pLo}%) → likely unfinished, extended wait window (keep listening)",
    commitDetail: "Confirmed: silence ({s1}ms) reached window ({win}ms){eou}{kind}{pf}",
    commitKindTerminal: " · farewell cue tightened window",
    commitKindHesitation: " · hesitation cue extended window",
    commitKindDigit: " · digit dictation mode",
    commitPfHit: " · prefetch hit (saved {ms}ms)",
    bargePendingDetail: "Stage 1 (OnsetGate): echo-clean user voice detected → softly ducked AI volume while keeping generation alive to check barge-in vs. backchannel",
    bargeReasonDLong: "Continuous user speech exceeded long-speech threshold (d_long)",
    bargeReasonEscape: "Matched escape interrupt keyword",
    bargeReasonClassifier: "Classifier confirmed real interruption intent",
    bargeReasonDefault: "Confirmed interruption ({reason})",
    bargeInterruptedDetail: "Confirmed reason: {reason}{text} · detected in {ms}ms · truncated memory to heard position",
    bargeResumeNoText: "Brief sound with no interrupt text (resumed on timeout)",
    bargeResumeBc: "Recognized “{text}” as brief backchannel (not an interruption) → resumed AI playback",
    traceLatePartialTag: "ASR Revised",
    traceLatePartialDesc: "Streaming ASR finalized trailing words before AI spoke — updated your message",
    traceLatePartialDetail: "Late ASR finalization arrived during {stage} — cancelled draft and merged revised text",
    eouGaugeDual: "{eou}% (A {audio}% / T {text}%)",
    eouGaugeAudioOnly: "{eou}% (A {audio}% / T —)",
    detNone: "None",

    brainPrefetchTitle: "Almost done — quietly drafting a reply ahead…",
    brainPrefetchSub: "Triggered zero-side-effect Speculative Prefetch to shave off response latency if you're done.",
    tracePrefetchTag: "Prefetch",
    tracePrefetchDesc: "Quietly started drafting an LLM reply early to reduce wait time",
    mkPrefetch: "Prefetch",

    tracePromotedTag: "Prefetch Hit",
    tracePromotedDescSaved: "Early draft matched — saved ~{ms}ms of response latency",
    tracePromotedDesc: "Early draft matched and accelerated the reply",
    mkPromoted: "Hit",
    milestonePromoted: "⚡ Speculative prefetch hit — saved ~{ms}ms",

    traceCancelPfTag: "Prefetch Drop",
    traceCancelPfDesc: "You kept speaking — discarded the early draft cleanly",

    traceCommitTag: "Turn Done",
    traceCommitDesc: "Confirmed you finished speaking ({ms}ms) — generating reply",
    mkCommit: "Commit",
    focusEouCommitted: "Confirmed done",
    waveCommitted: "Turn confirmed · generating reply",

    brainToolTitle: "Calling tool ({tool})…",
    brainToolSub: "Can play filler audio on long lookups; you can still interrupt and roll back anytime.",
    traceToolTag: "Tool Call",
    traceToolDesc: "AI is calling tool “{tool}” for information",
    mkTool: "Tool",

    waveLlmFirst: "AI started generating (TTFT {ms}ms)",
    waveTtsFirst: "AI started speaking · E2E {ms}ms",
    traceTtsFirstTag: "AI Voice",
    traceTtsFirstDesc: "AI started speaking (E2E {ms}ms) — barge-in monitoring armed",
    mkTtsFirst: "AI",
    bubbleInspectTitle: "Click to jump to waveform & decision storyline ({ts})",
    inspectBadge: "INSPECT · {ts}",
    focusBargeArmed: "Interrupt anytime",
    focusBargeHalfDuplex: "Half-duplex",

    waveBargePending: "Overlap detected · checking barge-in vs. backchannel",
    focusBargePending: "Ducking & checking",
    traceBargePendingTag: "Barge Check",
    traceBargePendingDesc: "Heard you speak — softly ducked volume to tell real barge-in from “uh-huh”",
    mkBargePending: "Check",
    milestoneBargePending: "⏸ Heard you speak — softly ducking to check interruption vs. backchannel…",

    waveBcFiltered: "Backchannel filtered · resuming playback",
    focusBargeBc: "Backchannel passed",
    bcFallbackWord: "brief backchannel",
    traceBcTag: "Backchannel",
    traceBcDesc: "Recognized “{text}” as a backchannel — resumed AI smoothly",
    mkBc: "Pass",
    milestoneBc: "✓ Backchannel (“{text}”) — not an interruption, resuming",

    focusBargeEcho: "Echo filtered",
    traceEchoTag: "Echo Gate",
    traceEchoDesc: "Suspected speaker echo bleed — ignored to prevent false barge-in",
    mkEcho: "Echo",

    waveInterrupted: "Confirmed barge-in · stopped playback & listening",
    brainInterruptedTitle: "Confirmed interruption — stopped AI and listening to you",
    brainInterruptedSub: "Cancelled remaining speech and truncated AI memory to what you actually heard (Stage 2 barge-in).",
    focusBargeInterrupted: "Interrupted & stopped",
    traceInterruptedTag: "Interrupted",
    traceInterruptedDesc: "Confirmed barge-in — stopped playback{stop} and truncated memory",
    stopSuffix: " ({ms}ms stop)",
    mkInterrupted: "Barge",
    milestoneInterrupted: "⚡ Confirmed barge-in — AI stopped{stop}, your turn",

    focusHangupPending: "Auto-hangup next",
    waveFarewellEnd: "Farewell spoken · hanging up automatically",
    brainFarewellTitle: "Farewell complete — ending call automatically",
    brainFarewellSub: "AI detected conversation closure and triggered automatic hangup ([[END_CALL]]).",
    traceFarewellTag: "Auto Hangup",
    traceFarewellDesc: "Detected farewell intent — hanging up automatically after closing line",
    mkFarewell: "Hangup",
    milestoneFarewell: "📞 Farewell detected — hanging up automatically",

    focusBargeWait: "Waiting next turn",
    waveListening: "Done speaking · listening for you",

    waveLateCont: "You continued speaking · merged into same turn",
    brainLateContTitle: "You weren't done yet — cancelled draft and merging",
    brainLateContSub: "Detected late continuation before AI spoke; cancelled generation and kept your turn open.",
    focusEouLateCont: "Continuing turn",
    traceLateContTag: "Merged",
    traceLateContDesc: "You added more before AI spoke — cancelled draft and merged seamlessly",
    mkLateCont: "Merge",
    milestoneLateCont: "↩ Detected continuation — cancelled draft and merged",

    waveAgentStopped: "AI stopped · listening to you",

    focusHangupSilence: "Silence timeout",
    waveSilenceTimeout: "No speech detected for a while",
    traceSilenceTag: "Silence",
    traceSilenceDesc: "No user speech detected for an extended period — preparing prompt or hangup",
    mkSilence: "Idle",

    traceDegradedFallbackTag: "Fallback",
    traceDegradedFallbackDesc: "Inference worker timed out briefly — fell back smoothly without breaking call",
    mkDegraded: "Fallback",
    traceDegradedErrTag: "Degraded",
    traceDegradedErrDesc: "Upstream service ({comp}) degraded — check network or credentials",
    mkAlert: "Alert",

    traceHesitationTag: "Pause Hold",
    traceHesitationDesc: "Detected hesitation cue — extended wait window to avoid cutting you off",
    mkHesitation: "Hold",
    focusEouHold: "Holding ({ms})",
    extendedWord: "extended",

    traceTerminalTag: "Farewell Cue",
    traceTerminalDesc: "Detected farewell phrasing — tightening response to wrap up",
    mkTerminal: "Bye",
    focusHangupFarewell: "Farewell cue",

    traceDigitTag: "Digit Hold",
    traceDigitDesc: "Detected number dictation — extending wait window so you aren't cut off",
    mkDigit: "Digit",
    focusEouDigit: "Digit mode ({ms})",

    callEndAgent: "Farewell detected — hung up automatically",
    callEndSilence: "No speech timeout — hung up automatically",
    callEndOther: "Call ended ({reason})",
    focusHangupEnded: "Hung up",
    focusHangupAuto: "Auto hung up",
    traceCallEndTag: "Call Ended",
    mkCallEnd: "End",
    errUnknown: "Unknown server error",

    waveEndedHint: "Call ended · Click waveform, transcript, or storyline to inspect",
    brainEndedTitle: "Call ended (records preserved)",
    brainEndedSub: "Click any transcript message, waveform position, or storyline entry to inspect the engine decision at that moment.",
  },

  zh: {
    pageTitle: "voxflow · 全双工实时语音测试台",
    statusIdle: "待机中",
    statusLiveWebRTC: "通话中 · WebRTC",
    statusLiveWS: "通话中 · WS",
    statusLiveLang: "通话中 ({lang})",
    statusSwitchingLang: "正在切换语言…",
    statusCallEnded: "通话已挂断",
    statusEndedReason: "通话结束 ({reason})",
    statusError: "连接异常",
    statusFailed: "连接失败: {msg}",

    btnStart: "开始通话",
    btnStop: "挂断",
    uiLangTitle: "切换界面语言 (English / 中文)",

    transportWebRTC: "WebRTC (Opus · 原生 AEC3)",
    transportWS: "WebSocket (PCM)",
    transportHintWebRTC: "WebRTC 原生回声消除已就绪 · 扬声器或耳机均可 · 刷新前保留全部记录",
    transportHintWS: "WebSocket PCM 模式 · 建议佩戴耳机获得更好回声控制 · 刷新前保留全部记录",

    langCodeSwitch: "中文 + English (混说)",
    langMulti: "自动识别 (多语种)",
    langMultiGladia: "自动识别 (多语种 · 混说)",
    langMultiDeepgram: "自动识别 (多语种 · 不含中文)",

    themeAuto: "自动",
    themeLight: "浅色",
    themeDark: "深色",
    archTitle: "后端实时架构流 · Backend Live Flow",
    inspectorTitle: "后端逐模块决策透视",
    inspectorToggle: "模块详情",
    inspectorClose: "收起 ✕",
    hudIdle: "点击「开始通话」，实时观察后端各模块处理流向、交互耗时与全双工打断控制。",
    hudEnded: "通话已结束 · 拖动下方声波或点击回放，可逐帧重演后端架构处理动画。",
    btnPlay: "回放",
    btnPause: "暂停",
    btnPrevEvent: "◀ 上一帧",
    btnNextEvent: "下一帧 ▶",
    waveCenterHead: "中央播放头",
    transcriptTitle: "实时通话记录 · Live Conversation",
    emptyTitle: "准备好体验全双工语音对话了吗？",
    emptyDesc:
      "点击右上角「开始通话」即可自然对话。你可以随时停顿思考、报数字、说“嗯/好的”，或直接插话打断 AI",

    brainCardTitle: "引擎此刻在做什么 · Live Brain",
    stepListen: "听声音",
    stepEou: "判说完",
    stepThink: "想回复",
    stepSpeak: "播语音",
    stepControl: "打断/挂机",

    focusEouLabel: "说完判断",
    focusBargeLabel: "打断监测",
    focusHangupLabel: "挂机检测",
    focusEouIdle: "等待开口",
    focusBargeIdle: "未播报",
    focusBargeReady: "已就绪",
    focusHangupNormal: "正常通话",

    stageIdleBadge: "待机 · IDLE",
    stageIdleTitle: "等待开始通话",
    stageIdleSub:
      "点击「开始通话」后，这里会实时解说系统是在听你说话、判断是否说完、检测插话打断，还是准备自动挂机。",

    stageListeningBadge: "聆听中 · LISTENING",
    stageListeningTitle: "正在安静聆听，随时可以开口",
    stageListeningSub:
      "麦克风已开启，声学前端正在过滤底噪并等待人声信号（VAD 待命）。",

    stageSpeakingBadge: "听你说话 · USER SPEAKING",
    stageSpeakingTitle: "正在听你说话并实时转写",
    stageSpeakingSub:
      "一边识别你说的内容（流式 ASR），一边监测语音活动（VAD），不会在你换气时抢话。",

    stageEvaluatingBadge: "判停中 · EVALUATING EOU",
    stageEvaluatingTitle: "检测到你停顿了，正在判断有没有说完…",
    stageEvaluatingSub:
      "结合声学停顿（Smart Turn）与双头语义完整度（Granite-97M）动态计算等待窗口，确认说完再接话。",

    stageBargeBadge: "判打断中 · BARGE PENDING",
    stageBargeTitle: "听到你开口了，正在判断是真打断还是“嗯/好的”",
    stageBargeSub:
      "已先轻柔压低 AI 音量（duck）并保持后台生成，快速识别附和词与真实插话。",

    stageThinkingBadge: "思考回复 · THINKING",
    stageThinkingTitle: "确认你说完了，正在组织回复",
    stageThinkingSub:
      "大模型正在流式生成回答；如果你突然想补充，继续说话也会自动合并。",

    stageAgentBadge: "AI 播报中 · AGENT SPEAKING",
    stageAgentTitle: "AI 正在说话（随时可以插话打断）",
    stageAgentSub:
      "匀速播报语音（20ms Pacer），同时用回声门控持续监测你是否开口插话。",

    waveTitle: "实时声波 · Acoustic Monitor",
    waveWaiting: "等待声音输入",
    waveUserMic: "你的声音 (Mic)",
    waveAgentTts: "AI 声音 (TTS)",
    waveScrubHint: "点击声波或拖动进度条可定位当时决策",

    storyTitle: "通话全过程 · 引擎决策故事线",
    storyEmpty:
      "通话开始后，每一次「判断是否说完 / 推测预取 / 识别插话或附和词 / 决定挂机」都会按时间记录在这里，点击任意条目可展开专业明细并定位声波。",
    jumpWave: "定位声波 {ts}",

    techDrawerTitle: "专业指标与底层检测明细（EOU / VAD / 延迟）",
    techSubHint: "当前时刻实时指标 · 点击对话、声波或故事线自动联动切换",
    meterSilenceLabel: "停顿等待倒计时 · Endpoint Silence Wait",
    meterEouLabel: "说完概率 · EOU Probability (声学 + 语义融合)",
    detVadName: "VAD 语音活动",
    detHesitationName: "停顿词 · Hesitation",
    detTerminalName: "告别词 · Farewell",
    detDigitName: "数字听写 · Digit",
    detControlName: "会话控制 · Barge-in / Continuation / Hangup",
    latS1: "S1 判停 EOU",
    latS4: "S4 首字 LLM",
    latS5: "S5 合成 TTS",
    latE2E: "端到端 E2E",
    rawDrawerTitle: "原始底层事件流 · Raw Timeline Events",

    roleUser: "你",
    roleAgent: "AI 助手",
    tagLiveAsr: "实时识别中",
    tagS1: "判停 {ms}ms",
    tagHesitation: "停顿延长",
    tagTerminal: "告别意图",
    tagDigit: "数字报号",
    tagEouPct: "说完把握 {pct}%",
    tagThinking: "思考中",
    tagGenerating: "正在生成",
    tagSpeaking: "正在播报",
    tagInterrupted: "已被打断",
    tagAutoHangup: "告别自动挂机",
    tagE2e: "总耗时 {ms}ms",
    tagAborted: "通话中断",
    bubbleThinking: "正在思考回复…",
    bubbleGenerating: "正在组织回复…",
    bubbleSpeaking: "正在播报…",
    callDivider: "第 {num} 通通话 · Call #{num}",
    traceDivider: "── 第 {num} 通通话 · Call #{num} ──",

    waveVadStart: "检测到你开口说话",
    focusEouSpeaking: "正在说话",
    traceVadStartTag: "听到人声",
    traceVadStartDesc: "检测到你开口说话，开始实时转写",
    mkVadStart: "开口",

    waveVadEnd: "检测到停顿 · 正在判断是否说完 ({ms}ms)",
    focusEouChecking: "判断中 ({ms}ms)",
    traceVadEndTag: "判断说完",
    traceVadEndDesc: "检测到你停顿了，正在判断是否已经说完",
    mkVadEnd: "停顿",

    waveEmptyNoise: "过滤掉一次无效杂音",
    focusEouNoise: "过滤杂音",
    traceNoiseTag: "过滤杂音",
    traceNoiseDesc: "只听到短暂环境声、没有有效文字，自动忽略",

    focusEouDone: "大概率说完 {pct}%",
    focusEouContinue: "可能继续说 {pct}%",
    brainEouDoneTitle: "模型判断你大概率说完了，马上接话",
    brainEouContinueTitle: "感觉你只是停顿思考，再多等你一会儿…",
    brainEouSub: "声学 + 语义综合评估说完把握 {pct}%，动态等待窗口 {ms}ms（EOU）。",
    waveEouMarker: "说完把握 {pct}% · 等待 {ms}ms",
    traceEouTag: "说完打分",
    traceEouDoneDesc: "模型判断你大概率说完了（把握 {pct}%），准备接话",
    traceEouWaitDesc: "感觉你还没说完（把握 {pct}%），多等你 {ms}ms",
    eouDetailDual: "综合 {eou}% · 声学音调 {audio}%{audioMs} · 文本语义 {text}%{textMs} · 窗口 {win}ms · 判定：{verdict}",
    eouDetailAudioOnly: "综合 {eou}% · 声学音调 {audio}%{audioMs} · 文本语义 未触发(仅声学) · 窗口 {win}ms · 判定：{verdict}",
    eouVerdictHigh: "超过高阈值 p_hi({pHi}%)，收紧等待窗口，静默达标即确认说完",
    eouVerdictMid: "处于中间区间 p_lo({pLo}%)~p_hi({pHi}%)，按动态窗口继续观察静默",
    eouVerdictLow: "低于低阈值 p_lo({pLo}%)，判定还没说完，延长等待窗口继续听",
    commitDetail: "确认原因：静默时长（{s1}ms）达到等待窗口（{win}ms）{eou}{kind}{pf}",
    commitKindTerminal: " · 命中告别词收紧窗口",
    commitKindHesitation: " · 命中停顿词延长窗口",
    commitKindDigit: " · 报号模式延长窗口",
    commitPfHit: " · 命中推测预取（省 {ms}ms）",
    bargePendingDetail: "阶段 1（OnsetGate 回声门控通过）：检测到清晰人声，先轻柔压低 AI 音量（duck）并保留后台生成，等待确认是真打断还是附和词",
    bargeReasonDLong: "持续说话超过长语音阈值（d_long），判定为真实插话",
    bargeReasonEscape: "命中即时打断关键词，立即刹停",
    bargeReasonClassifier: "语义分类器判定为真实打断意图（非附和词）",
    bargeReasonDefault: "确认打断（{reason}）",
    bargeInterruptedDetail: "确认原因：{reason}{text} · 检测耗时 {ms}ms · 已按实际听到的进度截断 AI 记忆",
    bargeResumeNoText: "仅检测到短暂声音、未识别出有效插话文本，超时后自动恢复 AI 播报",
    bargeResumeBc: "识别到「{text}」属于简短附和词（非打断），已无缝恢复 AI 播报",
    traceLatePartialTag: "识别修正",
    traceLatePartialDesc: "AI 开口前收到了更完整的 ASR 定稿，已自动撤回草稿并更新你的话",
    traceLatePartialDetail: "在 {stage} 阶段收到延迟到达的 ASR 定稿（late_partial_final），已合并修正文本并重新生成",
    eouGaugeDual: "{eou}%（声 {audio}% / 语 {text}%）",
    eouGaugeAudioOnly: "{eou}%（声 {audio}% / 语 —）",
    detNone: "未触发",

    brainPrefetchTitle: "判断你快说完了，正在提前悄悄准备回答…",
    brainPrefetchSub: "触发零副作用推测预取（Speculative Prefetch），若确认说完可直接省下等待时间。",
    tracePrefetchTag: "推测预取",
    tracePrefetchDesc: "提前悄悄开始构思回复，争取减少等待时间",
    mkPrefetch: "预取",

    tracePromotedTag: "预取命中",
    tracePromotedDescSaved: "提前准备的回答直接用上了，省下约 {ms}ms",
    tracePromotedDesc: "提前准备的回答直接命中并加速输出",
    mkPromoted: "命中",
    milestonePromoted: "⚡ 命中推测预取，省下约 {ms}ms 等待",

    traceCancelPfTag: "取消预取",
    traceCancelPfDesc: "你接着补充了内容，已自动丢弃刚才提前准备的草稿",

    traceCommitTag: "确认说完",
    traceCommitDesc: "确认你说完了（耗时 {ms}ms），开始生成回复",
    mkCommit: "确认",
    focusEouCommitted: "已确认说完",
    waveCommitted: "已确认说完 · 正在生成回答",

    brainToolTitle: "正在调用工具查询信息（{tool}）…",
    brainToolSub: "如耗时较长可播放过渡填充语，你随时可以开口打断并回滚。",
    traceToolTag: "调用工具",
    traceToolDesc: "AI 正在调用工具「{tool}」获取信息",
    mkTool: "工具",

    waveLlmFirst: "AI 开始生成回复 (首字 {ms}ms)",
    waveTtsFirst: "AI 开始播报 · 总响应 {ms}ms",
    traceTtsFirstTag: "AI 播报",
    traceTtsFirstDesc: "AI 开始播报语音（总响应 {ms}ms），打断监测已开启",
    mkTtsFirst: "播报",
    bubbleInspectTitle: "点击定位声波并展开对应决策故事线 ({ts})",
    inspectBadge: "溯源 · {ts}",
    focusBargeArmed: "随时可插话",
    focusBargeHalfDuplex: "单工播报中",

    waveBargePending: "检测到叠声 · 正在判断是否真打断",
    focusBargePending: "轻柔压低音量确认中",
    traceBargePendingTag: "检测打断",
    traceBargePendingDesc: "听到你开口了，先轻柔压低音量，判断是真打断还是“嗯/好的”",
    mkBargePending: "判打断",
    milestoneBargePending: "⏸ 听到你开口，先压低音量判断是真打断还是附和词…",

    waveBcFiltered: "识别为附和词 · 无缝恢复播报",
    focusBargeBc: "附和词已放行",
    bcFallbackWord: "简短附和词",
    traceBcTag: "附和词放行",
    traceBcDesc: "识别到只是「{text}」，不算打断，无缝恢复 AI 播报",
    mkBc: "放行",
    milestoneBc: "✓ 识别为附和词（{text}），不打断、继续播报",

    focusBargeEcho: "已过滤扬声器回声",
    traceEchoTag: "回声过滤",
    traceEchoDesc: "检测到疑似扬声器回声泄露，已自动屏蔽、不误触发打断",
    mkEcho: "回声",

    waveInterrupted: "确认你要打断 · 已立刻停播并听你说",
    brainInterruptedTitle: "确认你要插话，已立刻停播并切回听你说话",
    brainInterruptedSub: "已取消剩余语音合成，并按你实际听到的位置截断对话记忆（两阶段打断 Stage 2）。",
    focusBargeInterrupted: "已打断并停播",
    traceInterruptedTag: "确认打断",
    traceInterruptedDesc: "确认你要插话，立刻停止 AI 播报{stop}并按已听进度截断记忆",
    stopSuffix: "（{ms}ms 刹停）",
    mkInterrupted: "打断",
    milestoneInterrupted: "⚡ 确认打断，AI 已停播{stop}，轮到你说",

    focusHangupPending: "准备自动挂机",
    waveFarewellEnd: "告别播报完成 · 即将自动挂断",
    brainFarewellTitle: "告别语已说完，正在自动挂断通话",
    brainFarewellSub: "AI 判断对话已完成并触发告别挂机信号（[[END_CALL]]）。",
    traceFarewellTag: "告别挂机",
    traceFarewellDesc: "检测到告别结束意图，播完最后一句后自动挂断",
    mkFarewell: "挂机",
    milestoneFarewell: "📞 检测到告别意图，播完后自动挂机",

    focusBargeWait: "等待下轮播报",
    waveListening: "播报完毕 · 正在听你说话",

    waveLateCont: "检测到你继续补充 · 已合并到同一句话",
    brainLateContTitle: "发现你还没说完，已撤回思考并继续听你补充",
    brainLateContSub: "在 AI 还没开口前检测到续说（Late Continuation），已自动取消刚才的生成并合并上下文。",
    focusEouLateCont: "检测到续说，继续听",
    traceLateContTag: "续说合并",
    traceLateContDesc: "AI 还没开口前你又补充了话，已自动撤回生成并合并",
    mkLateCont: "续说",
    milestoneLateCont: "↩ 检测到你继续补充，已取消刚才的思考并合并续说",

    waveAgentStopped: "AI 已停播 · 正在听你说话",

    focusHangupSilence: "长时间静音提示",
    waveSilenceTimeout: "长时间未检测到说话",
    traceSilenceTag: "静音超时",
    traceSilenceDesc: "长时间没有检测到你说话，准备提醒或自动挂机",
    mkSilence: "超时",

    traceDegradedFallbackTag: "兜底降级",
    traceDegradedFallbackDesc: "底层推理模型短暂超时，已自动切换兜底规则不影响通话",
    mkDegraded: "降级",
    traceDegradedErrTag: "降级告警",
    traceDegradedErrDesc: "外部服务（{comp}）出现异常，请检查网络或配置",
    mkAlert: "告警",

    traceHesitationTag: "多等一会",
    traceHesitationDesc: "识别到犹豫停顿，自动放宽等待避免抢话",
    mkHesitation: "停顿",
    focusEouHold: "多等你一会 ({ms})",
    extendedWord: "延长",

    traceTerminalTag: "告别意图",
    traceTerminalDesc: "听出你在告别，加快响应并准备收尾",
    mkTerminal: "告别",
    focusHangupFarewell: "识别到告别词",

    traceDigitTag: "报号延长",
    traceDigitDesc: "检测到正在报数字/号码，拉长等待时间防止打断",
    mkDigit: "数字",
    focusEouDigit: "报号模式 ({ms})",

    callEndAgent: "检测到告别意图，已自动挂机",
    callEndSilence: "长时间无人说话，已自动挂机",
    callEndOther: "通话已结束 ({reason})",
    focusHangupEnded: "已挂断",
    focusHangupAuto: "告别自动挂机",
    traceCallEndTag: "通话结束",
    mkCallEnd: "结束",
    errUnknown: "服务端返回未知错误",

    waveEndedHint: "通话已结束 · 点击声波、对话记录或故事线均可定位溯源",
    brainEndedTitle: "通话已结束（记录已保留）",
    brainEndedSub: "点击左侧任意对话记录、声波位置或下方故事线条目，均可同步定位声波并查看当时的引擎决策。",
  },
};

function detectInitialLang() {
  try {
    const param = new URLSearchParams(location.search).get("ui");
    if (param === "zh" || param === "en") return param;
    const saved = localStorage.getItem(STORAGE_KEY);
    if (saved === "zh" || saved === "en") return saved;
  } catch {
    // Ignore storage/location errors in non-browser tests.
  }
  return "en";
}

let currentLang = detectInitialLang();

export function getUiLang() {
  return currentLang;
}

export function setUiLang(lang) {
  currentLang = lang === "zh" ? "zh" : "en";
  try {
    localStorage.setItem(STORAGE_KEY, currentLang);
  } catch {
    // Ignore storage errors (private mode, etc.).
  }
  return currentLang;
}

export function t(key, params) {
  const dict = MESSAGES[currentLang] || MESSAGES.en;
  let str = dict[key] !== undefined ? dict[key] : (MESSAGES.en[key] ?? key);
  if (params) {
    for (const [k, v] of Object.entries(params)) {
      str = str.replaceAll(`{${k}}`, String(v));
    }
  }
  return str;
}
