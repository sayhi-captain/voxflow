package session

import (
	"context"
	"strings"
	"testing"
	"time"

	"github.com/sayhi-captain/voxflow/internal/arbiter"
	"github.com/sayhi-captain/voxflow/internal/clock"
	"github.com/sayhi-captain/voxflow/internal/experiment"
	"github.com/sayhi-captain/voxflow/internal/lang"
	"github.com/sayhi-captain/voxflow/internal/provider"
	"github.com/sayhi-captain/voxflow/internal/state"
	"github.com/sayhi-captain/voxflow/internal/telemetry"
	"github.com/sayhi-captain/voxflow/internal/vad"
)

type streamTestLLM struct {
	reply string
}

func (l streamTestLLM) Generate(_ context.Context, _ provider.LLMRequest, sink func(provider.LLMChunk)) error {
	sink(provider.LLMChunk{Text: l.reply, Final: true})
	return nil
}

type streamTestTTS struct {
	samples int
}

type streamTestTTSIn struct {
	sink    func(provider.TTSAudio)
	samples int
	first   bool
}

func (t streamTestTTS) Open(_ context.Context, _ provider.TTSRequest, sink func(provider.TTSAudio)) (provider.TTSInput, error) {
	return &streamTestTTSIn{sink: sink, samples: t.samples, first: true}, nil
}

func (in *streamTestTTSIn) Push(text string, last bool) error {
	if text != "" {
		pcm := make([]int16, in.samples)
		for i := range pcm {
			pcm[i] = 1000
		}
		in.sink(provider.TTSAudio{First: in.first, PCM: pcm})
		in.first = false
	}
	if last {
		in.sink(provider.TTSAudio{Final: true})
	}
	return nil
}

func TestSessionTwoStageBackchannelDuckAndResume(t *testing.T) {
	clk := clock.NewVirtual()
	cfg := experiment.Default()
	cfg.Providers.MockRouteMs = 0
	cfg.Barge.Strategy = arbiter.BargeTwoStage
	cfg.Barge.BoundaryStartMs = 0

	tl := telemetry.NewTimeline()
	var ctrls []PlayoutControl
	s := New(Deps{
		ID:     1,
		Clock:  clk,
		Cfg:    cfg,
		Policy: arbiter.NewFixed(clock.MsToSamples(200)),
		LLM:    &provider.MockLLM{Clock: clk, FirstChunkIn: 5 * time.Millisecond, Reply: "long agent answer"},
		TTS:    &provider.MockTTS{Clock: clk, TTFB: 10 * time.Millisecond, ReplyDurMs: 3000},
		Rec:    tl,
		OnPlayoutControl: func(c PlayoutControl) {
			ctrls = append(ctrls, c)
		},
	})
	s.Start(nil)

	// User speaks 0..300 ms, silence commits at 500 ms, agent starts speaking ~515 ms.
	s.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: 0, Speaking: true})
	clk.Advance(300 * time.Millisecond)
	s.OnVAD(vad.Result{Event: vad.EventSpeechEnd, EventTs: clk.NowSamples()})
	clk.Advance(128 * time.Millisecond)
	s.Tick()
	clk.Advance(100 * time.Millisecond)
	s.Tick()
	clk.Advance(50 * time.Millisecond) // agent now Speaking

	if st := s.Stats().State; st != state.Speaking {
		t.Fatalf("expected Speaking, got %s", st)
	}

	// User says "uh-huh" (backchannel) and finishes speaking during agent speech.
	onsetTs := clk.NowSamples()
	s.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: onsetTs, Speaking: true})
	clk.Advance(96 * time.Millisecond)
	s.Tick()
	if st := s.Stats().State; st != state.InterruptPending {
		t.Fatalf("expected InterruptPending after onset gate, got %s", st)
	}

	clk.Advance(150 * time.Millisecond)
	s.OnVAD(vad.Result{Event: vad.EventSpeechEnd, EventTs: clk.NowSamples(), Speaking: false})
	s.OnASR(provider.ASRResult{Text: "uh-huh", Final: true})
	if st := s.Stats().State; st != state.Speaking {
		t.Fatalf("expected Speaking after backchannel resume, got %s", st)
	}

	if len(ctrls) < 2 || ctrls[0].Action != PlayoutDuck || ctrls[1].Action != PlayoutResume {
		t.Fatalf("expected [duck, resume] playout controls, got %+v", ctrls)
	}
	var sawFiltered, sawCancelled bool
	for _, e := range tl.Events() {
		if e.Type == telemetry.BackchannelFiltered {
			sawFiltered = true
		}
		if e.Type == telemetry.TTSCancelled {
			sawCancelled = true
		}
	}
	if !sawFiltered {
		t.Fatal("expected BackchannelFiltered telemetry event")
	}
	if sawCancelled {
		t.Fatal("backchannel must not trigger TTSCancelled")
	}
}

func TestSessionBargeInEscapeKeywordFlushAndContextTruncation(t *testing.T) {
	clk := clock.NewVirtual()
	cfg := experiment.Default()
	cfg.Providers.MockRouteMs = 0
	cfg.Barge.Strategy = arbiter.BargeTwoStage
	cfg.Barge.BoundaryStartMs = 0

	tl := telemetry.NewTimeline()
	var ctrls []PlayoutControl
	var texts []string
	s := New(Deps{
		ID:          1,
		Clock:       clk,
		Cfg:         cfg,
		Policy:      arbiter.NewFixed(clock.MsToSamples(200)),
		LLM:         streamTestLLM{reply: "First sentence explains the billing details. Second sentence lists all options."},
		STTS:        streamTestTTS{samples: 32000}, // 2000 ms of synthesized audio
		RequireText: true,
		Rec:         tl,
		Out:         func([]int16) {},
		OnText: func(role, text string) {
			texts = append(texts, role+": "+text)
		},
		OnPlayoutControl: func(c PlayoutControl) {
			ctrls = append(ctrls, c)
		},
	})
	s.Start(nil)

	// Turn 1 user utterance
	s.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: 0, Speaking: true})
	s.OnASR(provider.ASRResult{Text: "tell me about billing", Final: true})
	clk.Advance(300 * time.Millisecond)
	s.OnVAD(vad.Result{Event: vad.EventSpeechEnd, EventTs: clk.NowSamples()})
	clk.Advance(128 * time.Millisecond)
	s.Tick()
	clk.Advance(100 * time.Millisecond)
	s.Tick()

	// Pump 50 frames (1000 ms = 16000 samples) -> half of the 2000 ms reply.
	for i := 0; i < 50; i++ {
		clk.Advance(20 * time.Millisecond)
		s.PumpFrame()
	}
	if st := s.Stats().State; st != state.Speaking {
		t.Fatalf("expected Speaking, got %s", st)
	}
	// Report client played 16000 samples (50% of 32000).
	s.OnPlayoutAck(1, 16000)

	// User interrupts with escape keyword "wait"
	onsetTs := clk.NowSamples()
	s.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: onsetTs, Speaking: true})
	clk.Advance(96 * time.Millisecond)
	s.Tick()
	s.OnASR(provider.ASRResult{Text: "wait check my card", Final: false})

	if st := s.Stats().State; st != state.Listening {
		t.Fatalf("expected Listening after escape keyword interrupt, got %s", st)
	}
	// Check flush control was sent
	var sawFlush bool
	for _, c := range ctrls {
		if c.Action == PlayoutFlush && c.FadeOutMs == 10 {
			sawFlush = true
		}
	}
	if !sawFlush {
		t.Fatalf("expected PlayoutFlush(fade_out_ms=10), got %+v", ctrls)
	}
	// Check assistant history was truncated proportionally (~50%) WITHOUT synthetic
	// "... [interrupted]" markers so LLMs do not imitate mid-sentence ellipsis cutoffs.
	hist := s.History()
	if len(hist) != 2 || hist[1].Role != "assistant" {
		t.Fatalf("expected 2 history entries (user + truncated assistant), got %+v", hist)
	}
	if strings.Contains(hist[1].Content, "[interrupted]") || strings.HasSuffix(hist[1].Content, "...") {
		t.Fatalf("truncated assistant history must not contain synthetic markers, got %q", hist[1].Content)
	}
	if strings.Contains(hist[1].Content, "lists all options") {
		t.Fatalf("unspoken tail should have been truncated, got %q", hist[1].Content)
	}
	// Verify overlap text was promoted to the new user turn without losing opening words!
	if got := s.peekUserTextLocked(); got != "wait check my card" {
		t.Fatalf("promoted overlap text = %q, want %q", got, "wait check my card")
	}
}

func TestDynamicPerTurnLanguageDetection(t *testing.T) {
	s := New(Deps{
		ID:       1,
		Clock:    clock.NewVirtual(),
		Cfg:      experiment.Default(),
		Policy:   arbiter.NewFixed(clock.MsToSamples(500)),
		Rec:      telemetry.NewTimeline(),
		Language: "multi",
	})
	s.Start(nil)

	// Script fallback in multi mode: Chinese text -> "zh"
	s.updateDetectedLanguageLocked("", "你好，我想聊聊潜水")
	if got := s.effectiveLanguageLocked(); got != "zh" {
		t.Fatalf("effectiveLanguageLocked(zh text) = %q, want %q", got, "zh")
	}
	// ASR explicit detected_language overrides script fallback.
	s.updateDetectedLanguageLocked("en-US", "Hello there")
	if got := s.effectiveLanguageLocked(); got != "en-US" {
		t.Fatalf("effectiveLanguageLocked(en-US ASR) = %q, want %q", got, "en-US")
	}
	// Universal script detection across JA, KO, AR, RU, HI, TH, and Latin languages
	if got := lang.ResolveTurnLanguage("", "こんにちは"); got != "ja" {
		t.Fatalf("ResolveTurnLanguage(ja) = %q, want %q", got, "ja")
	}
	if got := lang.ResolveTurnLanguage("", "안녕하세요"); got != "ko" {
		t.Fatalf("ResolveTurnLanguage(ko) = %q, want %q", got, "ko")
	}
	if got := lang.ResolveTurnLanguage("es-ES", "Hola, quiero cambiar mi reserva"); got != "es-ES" {
		t.Fatalf("ResolveTurnLanguage(es-ES, Latin) = %q, want %q", got, "es-ES")
	}
	if got := lang.ResolveTurnLanguage("", "مرحبا كيف حالك"); got != "ar" {
		t.Fatalf("ResolveTurnLanguage(ar) = %q, want %q", got, "ar")
	}
	if got := lang.ResolveTurnLanguage("", "Привет мир"); got != "ru" {
		t.Fatalf("ResolveTurnLanguage(ru) = %q, want %q", got, "ru")
	}
	// Explicit SetLanguage clears per-turn detected override.
	s.SetLanguage("zh-CN")
	if got := s.effectiveLanguageLocked(); got != "zh-CN" {
		t.Fatalf("effectiveLanguageLocked after SetLanguage = %q, want %q", got, "zh-CN")
	}
	// Mismatched non-Latin ASR tag ("zh" on 100% Latin text) must be rejected (empty, not forced to "en").
	if got := lang.ResolveTurnLanguage("zh", "prepare forthediving"); got != "" {
		t.Fatalf("ResolveTurnLanguage(zh, Latin) = %q, want empty", got)
	}
	if got := lang.ResolveTurnLanguage("en", "自由潜水有点危险"); got != "zh" {
		t.Fatalf("ResolveTurnLanguage(en, Han) = %q, want %q", got, "zh")
	}

	// Transient non-Latin interim hallucination (e.g. Arabic "هلو") followed by
	// pure-Latin text ("Hello.") with empty ASR language must clear stale "ar"
	// instead of locking effectiveLanguageLocked() on "ar" for the whole call.
	s.SetLanguage("zh,en")
	s.updateDetectedLanguageLocked("", "هلو")
	if got := s.effectiveLanguageLocked(); got != "ar" {
		t.Fatalf("effectiveLanguageLocked(ar interim) = %q, want %q", got, "ar")
	}
	s.updateDetectedLanguageLocked("", "Hello.")
	if got := s.effectiveLanguageLocked(); got != "zh,en" {
		t.Fatalf("effectiveLanguageLocked after Latin correction = %q, want %q", got, "zh,en")
	}
	// Compatible Latin ASR tag stays preserved across subsequent Latin text,
	// and script-neutral punctuation/digits do not clear a detected language.
	s.updateDetectedLanguageLocked("en", "Hello.")
	s.updateDetectedLanguageLocked("", "123...")
	if got := s.effectiveLanguageLocked(); got != "en" {
		t.Fatalf("effectiveLanguageLocked after digits = %q, want %q", got, "en")
	}
}

func TestWordTimestampAccurateTruncation(t *testing.T) {
	s := New(Deps{
		ID:     1,
		Clock:  clock.NewVirtual(),
		Cfg:    experiment.Default(),
		Policy: arbiter.NewFixed(clock.MsToSamples(500)),
		Rec:    telemetry.NewTimeline(),
	})
	s.Start(nil)
	s.reply.WriteString("Your order will arrive tomorrow afternoon.")
	s.wordSpans = []provider.WordTimestamp{
		{Word: "Your", StartSec: 0.0, EndSec: 0.15},
		{Word: "order", StartSec: 0.16, EndSec: 0.35},
		{Word: "will", StartSec: 0.36, EndSec: 0.50},
		{Word: "arrive", StartSec: 0.52, EndSec: 0.80},
		{Word: "tomorrow", StartSec: 0.82, EndSec: 1.20},
		{Word: "afternoon.", StartSec: 1.22, EndSec: 1.60},
	}
	// Interrupted at 0.55 s (8800 samples @ 16 kHz) -> should keep "Your order will arrive"
	got := s.commitTruncatedReplyLocked(8800)
	if got != "Your order will arrive... [interrupted]" {
		t.Fatalf("commitTruncatedReplyLocked = %q, want %q", got, "Your order will arrive... [interrupted]")
	}
	if len(s.hist) != 1 || s.hist[0].Content != "Your order will arrive" {
		t.Fatalf("history = %+v, want clean word-aligned spoken text", s.hist)
	}
}

func TestWordTimestampCJKAndCodeSwitchAlignment(t *testing.T) {
	s := New(Deps{
		ID:     1,
		Clock:  clock.NewVirtual(),
		Cfg:    experiment.Default(),
		Policy: arbiter.NewFixed(clock.MsToSamples(500)),
		Rec:    telemetry.NewTimeline(),
	})
	s.Start(nil)
	s.reply.WriteString("好呀，喝咖啡不错。你是想去一家叫 Buildfor 的店，还是想说找家咖啡馆坐坐？")
	tokens := []string{"好", "呀", "，", "喝", "咖", "啡", "不", "错", "。", "你", "是", "想", "去", "一", "家", "叫", "B", "u", "i", "l", "d", "f", "o", "r", "的", "店"}
	for i, tok := range tokens {
		s.wordSpans = append(s.wordSpans, provider.WordTimestamp{
			Word:     tok,
			StartSec: float64(i) * 0.05,
			EndSec:   float64(i+1) * 0.05,
		})
	}
	// Last token ("店") starts at 1.25s; interrupt at 1.5s (24000 samples).
	got := s.commitTruncatedReplyLocked(24000)
	wantSpoken := "好呀，喝咖啡不错。你是想去一家叫 Buildfor 的店"
	if got != wantSpoken {
		t.Fatalf("commitTruncatedReplyLocked = %q, want %q", got, wantSpoken)
	}
	if len(s.hist) != 1 || s.hist[0].Content != wantSpoken {
		t.Fatalf("history = %+v, want %q", s.hist, wantSpoken)
	}
	// Fallback when TTS expands normalized text ("$5" -> "five dollars").
	if fb := joinSpokenTokens([]string{"好", "呀", "，", "five", "dollars", "!"}); fb != "好呀，five dollars!" {
		t.Fatalf("joinSpokenTokens = %q, want %q", fb, "好呀，five dollars!")
	}
}

func TestSkipPartialGraceOnHighConfidenceEOU(t *testing.T) {
	run := func(eouProb float64) bool {
		clk := clock.NewVirtual()
		cfg := experiment.Default()
		cfg.Endpoint.Arm = arbiter.StrategyDynamicProb
		cfg.Endpoint.PHi = 0.85
		cfg.Endpoint.PLo = 0.45
		cfg.Endpoint.WMinMs = 200
		cfg.Endpoint.WMaxMs = 1200
		tl := telemetry.NewTimeline()
		ep, err := arbiter.NewEndpoint(arbiter.EndpointConfig{
			Strategy:    arbiter.StrategyDynamicProb,
			WMinSamples: clock.MsToSamples(200),
			WMaxSamples: clock.MsToSamples(1200),
			PHi:         0.85,
			PLo:         0.45,
		})
		if err != nil {
			t.Fatal(err)
		}
		s := New(Deps{
			ID:          1,
			Clock:       clk,
			Cfg:         cfg,
			Policy:      ep,
			LLM:         streamTestLLM{reply: "ok"},
			STTS:        &fakeSTTS{},
			Rec:         tl,
			RequireText: true,
			Out:         func([]int16) {},
		})
		s.Start(nil)
		var now int64
		s.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: now, PtsSamples: now})
		s.OnASR(provider.ASRResult{Text: "Hello nice to meet you", Final: false})
		endTs := int64(8000)
		s.OnVAD(vad.Result{Event: vad.EventSpeechEnd, EventTs: endTs, PtsSamples: endTs})
		// Trigger EvaluatingEOU and simulate a TurnPredictor response.
		now = endTs + clock.MsToSamples(200)
		clk.AdvanceToSamples(now)
		s.Tick()
		s.mu.Lock()
		s.hasLastEOUProb = true
		s.lastEOUProb = eouProb
		if pa, ok := ep.(arbiter.ProbAware); ok {
			pa.OnEOUProb(eouProb, s.id.Turn(), now)
		} else {
			t.Fatal("dynamic_prob endpoint does not implement arbiter.ProbAware")
		}
		s.mu.Unlock()
		// Advance past WMax so policy.Tick returns Commit=true while s.interim != "".
		now = endTs + clock.MsToSamples(1250)
		clk.AdvanceToSamples(now)
		s.Tick()
		for _, e := range tl.Events() {
			if e.Type == telemetry.TurnCommitted {
				return true
			}
		}
		return false
	}

	if run(0.92) {
		t.Fatal("expected partial grace hold even when eou_prob >= P_hi with active interim")
	}
	if run(0.55) {
		t.Fatal("expected partial grace hold when eou_prob < P_hi with active interim")
	}
}

type capturePredictor struct {
	reqs []provider.TurnRequest
}

func (p *capturePredictor) PredictTurn(_ context.Context, req provider.TurnRequest, sink func(provider.TurnResult)) error {
	p.reqs = append(p.reqs, req)
	sink(provider.TurnResult{EOUProb: 0.30, AudioProb: 0.25, TextProb: 0.0})
	return nil
}

func TestStalePreResumeTextEvaluatesAudioOnly(t *testing.T) {
	clk := clock.NewVirtual()
	cfg := experiment.Default()
	cfg.Endpoint.Arm = arbiter.StrategyDynamicProb
	ep, err := arbiter.NewEndpoint(arbiter.EndpointConfig{
		Strategy:    arbiter.StrategyDynamicProb,
		BaseSamples: clock.MsToSamples(500),
		WMinSamples: clock.MsToSamples(200),
		WMaxSamples: clock.MsToSamples(1200),
		PHi:         0.85,
		PLo:         0.45,
	})
	if err != nil {
		t.Fatal(err)
	}
	pred := &capturePredictor{}
	s := New(Deps{
		ID:          1,
		Clock:       clk,
		Cfg:         cfg,
		Policy:      ep,
		Predictor:   pred,
		LLM:         streamTestLLM{reply: "ok"},
		STTS:        &fakeSTTS{},
		Rec:         telemetry.NewTimeline(),
		RequireText: true,
		Out:         func([]int16) {},
	})
	s.Start(nil)

	// First clause finalized.
	s.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: 0, PtsSamples: 0})
	s.OnASR(provider.ASRResult{Text: "Yeah, nice to meet you.", Final: true, Confidence: 0.98})
	end1 := clock.MsToSamples(500)
	s.OnVAD(vad.Result{Event: vad.EventSpeechEnd, EventTs: end1, PtsSamples: end1})
	clk.AdvanceToSamples(end1 + clock.MsToSamples(160))
	s.Tick()
	if len(pred.reqs) != 1 || pred.reqs[0].UserText != "Yeah, nice to meet you." {
		t.Fatalf("first eval reqs = %+v, want initial text", pred.reqs)
	}

	// User resumes speaking; ASR has NOT delivered the new words yet when pause #2 triggers.
	resumeTs := end1 + clock.MsToSamples(300)
	clk.AdvanceToSamples(resumeTs)
	s.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: resumeTs, PtsSamples: resumeTs})
	end2 := resumeTs + clock.MsToSamples(400)
	clk.AdvanceToSamples(end2)
	s.OnVAD(vad.Result{Event: vad.EventSpeechEnd, EventTs: end2, PtsSamples: end2})
	clk.AdvanceToSamples(end2 + clock.MsToSamples(160))
	s.Tick()
	if len(pred.reqs) != 2 {
		t.Fatalf("expected 2 predictor calls, got %d", len(pred.reqs))
	}
	if pred.reqs[1].UserText != "" {
		t.Fatalf("second eval sent stale pre-resume text %q, want empty (audio-only)", pred.reqs[1].UserText)
	}
}

func TestLatePartialFinalizationRescuesTrailingWordsInThinking(t *testing.T) {
	clk := clock.NewVirtual()
	cfg := experiment.Default()
	var committed []string
	s := New(Deps{
		ID:          1,
		Clock:       clk,
		Cfg:         cfg,
		Policy:      arbiter.NewFixed(clock.MsToSamples(500)),
		LLM:         streamTestLLM{reply: "Goodbye!"},
		STTS:        &fakeSTTS{},
		Rec:         telemetry.NewTimeline(),
		RequireText: true,
		OnText: func(role, text string) {
			if role == "user" {
				committed = append(committed, text)
			}
		},
		Out: func([]int16) {},
	})
	s.Start(nil)

	s.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: 0, PtsSamples: 0})
	s.OnASR(provider.ASRResult{Text: "Okay.", Final: false})
	endTs := clock.MsToSamples(400)
	s.OnVAD(vad.Result{Event: vad.EventSpeechEnd, EventTs: endTs, PtsSamples: endTs})

	// Advance past fixed silence + 450 ms grace so turn commits with has_partial=true.
	for now := endTs; now <= endTs+clock.MsToSamples(1060); now += clock.MsToSamples(32) {
		clk.AdvanceToSamples(now)
		s.Tick()
	}
	if s.Stats().State != state.Thinking {
		t.Fatalf("state = %s, want Thinking", s.Stats().State)
	}
	if len(committed) != 1 || committed[0] != "Okay." {
		t.Fatalf("first committed = %v, want [Okay.]", committed)
	}

	// Late ASRFinal arrives during Thinking (no new VAD SpeechStart) with trailing "bye-bye."
	s.OnASR(provider.ASRResult{Text: "Okay, bye-bye.", Final: true})
	if s.Stats().State != state.Listening {
		t.Fatalf("state after late partial finalization = %s, want Listening", s.Stats().State)
	}
	// Re-commit with the full rescued text (no duplication of "Okay.").
	for now := clk.NowSamples(); now <= clk.NowSamples()+clock.MsToSamples(700); now += clock.MsToSamples(32) {
		clk.AdvanceToSamples(now)
		s.Tick()
	}
	if len(committed) != 2 || committed[1] != "Okay, bye-bye." {
		t.Fatalf("committed texts = %v, want [Okay. Okay, bye-bye.]", committed)
	}
}

func TestAudioTextBarrierHoldsWhenResumedSpeechHasNoNewASRYet(t *testing.T) {
	clk := clock.NewVirtual()
	cfg := experiment.Default()
	cfg.Endpoint.Arm = arbiter.StrategyDynamicProb
	ep, err := arbiter.NewEndpoint(arbiter.EndpointConfig{
		Strategy:    arbiter.StrategyDynamicProb,
		BaseSamples: clock.MsToSamples(500),
		WMinSamples: clock.MsToSamples(200),
		WMaxSamples: clock.MsToSamples(1200),
		PHi:         0.85,
		PLo:         0.45,
	})
	if err != nil {
		t.Fatal(err)
	}
	var committed []string
	s := New(Deps{
		ID:          1,
		Clock:       clk,
		Cfg:         cfg,
		Policy:      ep,
		LLM:         streamTestLLM{reply: "ok"},
		STTS:        &fakeSTTS{},
		Rec:         telemetry.NewTimeline(),
		RequireText: true,
		OnText: func(role, text string) {
			if role == "user" {
				committed = append(committed, text)
			}
		},
		Out: func([]int16) {},
	})
	s.Start(nil)

	// Clause 1 finalized (s.interim == "").
	s.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: 0, PtsSamples: 0})
	s.OnASR(provider.ASRResult{Text: "Yeah, nice to meet you.", Final: true, Confidence: 0.98})
	end1 := clock.MsToSamples(400)
	s.OnVAD(vad.Result{Event: vad.EventSpeechEnd, EventTs: end1, PtsSamples: end1})
	clk.AdvanceToSamples(end1 + clock.MsToSamples(160))
	s.Tick()

	// User resumes clause 2 and finishes speaking; high audio_prob shrinks window to WMin (200 ms),
	// while streaming ASR has not emitted even the first partial for clause 2 yet.
	resumeTs := end1 + clock.MsToSamples(250)
	clk.AdvanceToSamples(resumeTs)
	s.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: resumeTs, PtsSamples: resumeTs})
	end2 := resumeTs + clock.MsToSamples(350)
	clk.AdvanceToSamples(end2)
	s.OnVAD(vad.Result{Event: vad.EventSpeechEnd, EventTs: end2, PtsSamples: end2})
	now := end2 + clock.MsToSamples(160)
	clk.AdvanceToSamples(now)
	s.Tick()
	if pa, ok := ep.(arbiter.ProbAware); ok {
		pa.OnEOUProb(0.95, s.id.Turn(), now)
	}
	// Advance past WMin (200 ms): must STILL hold in EvaluatingEOU (Audio-Text barrier).
	now = end2 + clock.MsToSamples(260)
	clk.AdvanceToSamples(now)
	s.Tick()
	if s.Stats().State != state.EvaluatingEOU {
		t.Fatalf("expected Audio-Text barrier to hold in EvaluatingEOU, got %s (committed=%v)", s.Stats().State, committed)
	}

	// Clause 2 ASRFinal arrives during grace -> commits immediately with full text.
	s.OnASR(provider.ASRResult{Text: "And how are you?", Final: true, Confidence: 0.96})
	if s.Stats().State != state.Thinking {
		t.Fatalf("expected immediate commit on clause 2 ASRFinal, got %s", s.Stats().State)
	}
	if len(committed) != 1 || committed[0] != "Yeah, nice to meet you. And how are you?" {
		t.Fatalf("committed = %v, want full combined utterance", committed)
	}
}

func TestBargeInContinuingSpeechArmsAudioTextBarrier(t *testing.T) {
	clk := clock.NewVirtual()
	cfg := experiment.Default()
	cfg.Barge.Strategy = arbiter.BargeTwoStage
	pred := &capturePredictor{}
	s := New(Deps{
		ID:          1,
		Clock:       clk,
		Cfg:         cfg,
		Policy:      arbiter.NewFixed(clock.MsToSamples(500)),
		Predictor:   pred,
		LLM:         streamTestLLM{reply: "ok"},
		STTS:        &fakeSTTS{},
		Rec:         telemetry.NewTimeline(),
		RequireText: true,
		Out:         func([]int16) {},
	})
	s.Start(nil)

	// Simulate interruptLocked promoting finalized "Okay." while user is still speaking.
	s.mu.Lock()
	_, _ = s.m.Apply(state.SilenceTrigger)
	_, _ = s.m.Apply(state.CommitReady)
	_, _ = s.m.Apply(state.FirstTTSFrame)
	_, _ = s.m.Apply(state.EchoCleanOnset)
	s.userSpeaking = true
	s.bargeFinals = []string{"Okay."}
	s.bargeInterim = ""
	s.interruptLocked(clock.MsToSamples(1000), arbiter.BargeDecision{Action: arbiter.BargeInterrupt, Reason: "d_long", Text: "Okay."})
	pending := s.hasPendingASRLocked()
	s.mu.Unlock()
	if !pending {
		t.Fatal("expected Audio-Text barrier armed after barge-in while user is still speaking")
	}

	// User finishes trailing words; PredictTurn runs before new ASR arrives -> must evaluate audio-only.
	endTs := clock.MsToSamples(1400)
	clk.AdvanceToSamples(endTs)
	s.OnVAD(vad.Result{Event: vad.EventSpeechEnd, EventTs: endTs, PtsSamples: endTs})
	clk.AdvanceToSamples(endTs + clock.MsToSamples(160))
	s.Tick()
	if len(pred.reqs) != 1 || pred.reqs[0].UserText != "" {
		t.Fatalf("barge-in continuation PredictTurn reqs = %+v, want audio-only empty UserText", pred.reqs)
	}
}

func TestDelayedPriorClauseFinalDoesNotClearFreshnessBarrier(t *testing.T) {
	clk := clock.NewVirtual()
	cfg := experiment.Default()
	cfg.Endpoint.Arm = arbiter.StrategyDynamicProb
	pred := &capturePredictor{}
	s := New(Deps{
		ID:          1,
		Clock:       clk,
		Cfg:         cfg,
		Policy:      arbiter.NewFixed(clock.MsToSamples(500)),
		Predictor:   pred,
		LLM:         streamTestLLM{reply: "ok"},
		STTS:        &fakeSTTS{},
		Rec:         telemetry.NewTimeline(),
		RequireText: true,
		Out:         func([]int16) {},
	})
	s.Start(nil)

	// Clause 1 arrives as partial, user pauses, then resumes speaking clause 2.
	s.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: 0, PtsSamples: 0})
	s.OnASR(provider.ASRResult{Text: "freediving is dangerous.", Final: false})
	end1 := clock.MsToSamples(400)
	s.OnVAD(vad.Result{Event: vad.EventSpeechEnd, EventTs: end1, PtsSamples: end1})
	clk.AdvanceToSamples(end1 + clock.MsToSamples(160))
	s.Tick()

	// User resumes speaking clause 2; while speaking, delayed ASRFinal for clause 1 arrives.
	resumeTs := end1 + clock.MsToSamples(250)
	clk.AdvanceToSamples(resumeTs)
	s.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: resumeTs, PtsSamples: resumeTs})
	s.OnASR(provider.ASRResult{Text: "freediving is dangerous.", Final: true, Confidence: 0.99})

	// User finishes clause 2; PredictTurn runs before clause 2 ASR arrives -> must be audio-only.
	end2 := resumeTs + clock.MsToSamples(350)
	clk.AdvanceToSamples(end2)
	s.OnVAD(vad.Result{Event: vad.EventSpeechEnd, EventTs: end2, PtsSamples: end2})
	clk.AdvanceToSamples(end2 + clock.MsToSamples(160))
	s.Tick()
	if len(pred.reqs) != 2 || pred.reqs[1].UserText != "" {
		t.Fatalf("second eval after delayed prior-clause final = %+v, want empty UserText (audio-only)", pred.reqs)
	}
}

func TestTTSFailureAfterEndCallMarkerStillHangsUp(t *testing.T) {
	clk := clock.NewVirtual()
	cfg := experiment.Default()
	var hangupReason string
	s := New(Deps{
		ID:          1,
		Clock:       clk,
		Cfg:         cfg,
		Policy:      arbiter.NewFixed(clock.MsToSamples(200)),
		LLM:         streamTestLLM{reply: "Goodbye! [[END_CALL]]"},
		STTS:        &fakeSTTS{},
		Rec:         telemetry.NewTimeline(),
		RequireText: true,
		OnHangup:    func(reason string) { hangupReason = reason },
		Out:         func([]int16) {},
	})
	s.Start(nil)

	s.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: 0, PtsSamples: 0})
	s.OnASR(provider.ASRResult{Text: "Okay, bye bye.", Final: true})
	endTs := clock.MsToSamples(300)
	s.OnVAD(vad.Result{Event: vad.EventSpeechEnd, EventTs: endTs, PtsSamples: endTs})
	for now := endTs; now <= endTs+clock.MsToSamples(300); now += clock.MsToSamples(32) {
		clk.AdvanceToSamples(now)
		s.Tick()
	}
	if s.Stats().State != state.Thinking {
		t.Fatalf("state = %s, want Thinking", s.Stats().State)
	}
	// Simulate TTS error (e.g. HTTP 402) after LLM already emitted [[END_CALL]].
	s.mu.Lock()
	gen := s.gen
	s.endCallPending = true
	s.failGenLocked(gen, "tts", context.DeadlineExceeded)
	s.mu.Unlock()
	if hangupReason != "agent_hangup" {
		t.Fatalf("hangupReason = %q, want agent_hangup", hangupReason)
	}
}

func TestDuplicateASRFinalAndPartialConfidence(t *testing.T) {
	clk := clock.NewVirtual()
	cfg := experiment.Default()
	s := New(Deps{
		ID:          1,
		Clock:       clk,
		Cfg:         cfg,
		Policy:      arbiter.NewFixed(clock.MsToSamples(500)),
		Rec:         telemetry.NewTimeline(),
		RequireText: true,
	})
	s.Start(nil)
	s.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: 0, PtsSamples: 0})
	s.OnASR(provider.ASRResult{Text: "And", Final: false, Confidence: 0.02})
	if s.lastASRConfidence != 0 {
		t.Fatalf("partial confidence poisoned lastASRConfidence: got %v, want 0", s.lastASRConfidence)
	}
	s.OnASR(provider.ASRResult{Text: "And", Final: true, Confidence: 0.88, StartSamples: 1000, EndSamples: 5000})
	if s.lastASRConfidence != 0.88 {
		t.Fatalf("final confidence not recorded: got %v, want 0.88", s.lastASRConfidence)
	}
	// Simulate silence after barge-in where Gladia re-emits duplicate final "And".
	s.OnVAD(vad.Result{Event: vad.EventSpeechEnd, EventTs: 6000, PtsSamples: 6000})
	s.OnASR(provider.ASRResult{Text: "And", Final: true, StartSamples: 1000, EndSamples: 5000})
	if got := s.peekUserTextLocked(); got != "And" {
		t.Fatalf("duplicate final was not deduplicated: got %q, want %q", got, "And")
	}
	// A genuine repeated word after a new SpeechStart with non-overlapping timestamps is preserved.
	s.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: 10000, PtsSamples: 10000})
	s.OnASR(provider.ASRResult{Text: "And", Final: true, StartSamples: 10500, EndSamples: 14000})
	if got := s.peekUserTextLocked(); got != "And And" {
		t.Fatalf("genuine repeat after new speech start was dropped: got %q, want %q", got, "And And")
	}
	// clearUserTextLocked resets confidence and end timestamp.
	s.clearUserTextLocked()
	if s.lastASRConfidence != 0 || s.lastFinalEndSamples != 0 {
		t.Fatalf("clearUserTextLocked did not reset conf/end: conf=%v end=%d", s.lastASRConfidence, s.lastFinalEndSamples)
	}
}
