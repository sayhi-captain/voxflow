package session

import (
	"bytes"
	"errors"
	"log/slog"
	"strings"
	"testing"

	"github.com/sayhi-captain/voxflow/internal/arbiter"
	"github.com/sayhi-captain/voxflow/internal/clock"
	"github.com/sayhi-captain/voxflow/internal/experiment"
	"github.com/sayhi-captain/voxflow/internal/provider"
	"github.com/sayhi-captain/voxflow/internal/state"
	"github.com/sayhi-captain/voxflow/internal/telemetry"
	"github.com/sayhi-captain/voxflow/internal/vad"
)

func TestFillerManagerLookupAndRoundRobin(t *testing.T) {
	var nilMgr *FillerManager
	if _, ok := nilMgr.Pick("en-US"); ok || nilMgr.HasClips("en-US") || nilMgr.Len() != 0 {
		t.Fatal("nil FillerManager should safely return empty")
	}

	fm := NewFillerManager(map[string][]FillerClip{
		"en-US": {
			{Name: "en_1", PCM: pcm(320, 11)},
			{Name: "en_2", PCM: pcm(320, 22)},
		},
		"zh-CN": {
			{Name: "zh_1", PCM: pcm(320, 33)},
		},
	})
	if fm.Len() != 3 {
		t.Fatalf("Len() = %d, want 3", fm.Len())
	}

	// Exact match & round-robin cycling.
	c1, ok := fm.Pick("en-US")
	if !ok || c1.Name != "en_1" || c1.PCM[0] != 11 {
		t.Fatalf("first en-US pick = %+v, %v", c1, ok)
	}
	c2, ok := fm.Pick("en_us")
	if !ok || c2.Name != "en_2" || c2.PCM[0] != 22 {
		t.Fatalf("second en_us pick = %+v, %v", c2, ok)
	}
	c3, ok := fm.Pick("en")
	if !ok || c3.Name != "en_1" {
		t.Fatalf("primary subtag en pick = %+v, %v", c3, ok)
	}

	// Chinese lookup (exact and primary subtag).
	cz, ok := fm.Pick("zh-CN")
	if !ok || cz.Name != "zh_1" || cz.PCM[0] != 33 {
		t.Fatalf("zh-CN pick = %+v, %v", cz, ok)
	}
	cz2, ok := fm.Pick("zh")
	if !ok || cz2.Name != "zh_1" {
		t.Fatalf("zh subtag pick = %+v, %v", cz2, ok)
	}

	// Empty / multi without explicit "default" bucket must NOT force English.
	if _, ok := fm.Pick("multi"); ok {
		t.Fatal("multi without default bucket should not force English fallback")
	}
	fm.Add("default", FillerClip{Name: "neutral_hum", PCM: pcm(160, 44)})
	cm, ok := fm.Pick("multi")
	if !ok || cm.Name != "neutral_hum" {
		t.Fatalf("multi pick with default = %+v, %v", cm, ok)
	}
	// Unknown language falls back to neutral default bucket.
	cf, ok := fm.Pick("fr-FR")
	if !ok || cf.Name != "neutral_hum" {
		t.Fatalf("fr-FR pick with default = %+v, %v", cf, ok)
	}
}

type fillerRig struct {
	*rig
	llm    *fakeLLM
	tts    *fakeSTTS
	frames [][]int16
	logBuf bytes.Buffer
}

func newFillerRig(t *testing.T, lang string, delayMs int, fm *FillerManager, bargeStrategy string) *fillerRig {
	t.Helper()
	cfg := experiment.Default()
	cfg.Providers.MockRouteMs = 0
	if err := cfg.Validate(); err != nil {
		t.Fatal(err)
	}
	clk := clock.NewVirtual()
	tl := telemetry.NewTimeline()
	fr := &fillerRig{
		llm: &fakeLLM{},
		tts: &fakeSTTS{},
	}
	logger := slog.New(slog.NewTextHandler(&fr.logBuf, &slog.HandlerOptions{Level: slog.LevelDebug}))
	var bargeCfg arbiter.BargeConfig
	if bargeStrategy != "" {
		bargeCfg = arbiter.DefaultBargeConfig()
		bargeCfg.Strategy = bargeStrategy
		bargeCfg.OnsetGateMs = 64
		bargeCfg.DVerifyMs = 128
		bargeCfg.DLongMs = 256
		bargeCfg.BoundaryStartMs = 0
		bargeCfg.BoundaryEndMs = 0
		bargeCfg.EchoEnergyFloorDB = -120
	}
	s := New(Deps{
		ID:            1,
		Clock:         clk,
		Cfg:           cfg,
		Policy:        arbiter.NewFixed(clock.MsToSamples(int64(cfg.Endpoint.FixedSilenceMs))),
		LLM:           fr.llm,
		STTS:          fr.tts,
		System:        "be brief",
		Language:      lang,
		RequireText:   true,
		Fillers:       fm,
		FillerDelayMs: delayMs,
		BargeCfg:      bargeCfg,
		Log:           logger,
		Out: func(f []int16) {
			fr.frames = append(fr.frames, append([]int16(nil), f...))
		},
		Rec: tl,
	})
	s.Start(nil)
	fr.rig = &rig{clk: clk, tl: tl, s: s, cfg: cfg}
	return fr
}

func (fr *fillerRig) speakAndCommit(text string) {
	fr.speechStart(0)
	fr.s.OnASR(provider.ASRResult{Text: text, Final: true})
	fr.speechEnd(16000)
	fr.run(16000 + 8000 + 3*blk)
}

func TestFillerPlaysAfterDelayAndSeamlesslyContinuesIntoTTS(t *testing.T) {
	fm := NewFillerManager(map[string][]FillerClip{
		"en-US": {{Name: "hmm_let_me_check", PCM: pcm(640, 42)}}, // 2 frames = 40ms
	})
	fr := newFillerRig(t, "en-US", 800, fm, "")
	fr.speakAndCommit("Check my account balance")

	if fr.s.Stats().State != state.Thinking {
		t.Fatalf("state = %s, want Thinking", fr.s.Stats().State)
	}

	// Before 800ms elapses, no filler audio is spliced.
	fr.clk.AdvanceSamples(clock.MsToSamples(700))
	fr.s.PumpFrame()
	if len(fr.frames) != 0 {
		t.Fatalf("frames before FillerDelayMs = %d, want 0", len(fr.frames))
	}

	// Once 800ms elapses with no TTS audio, filler is spliced immediately (0ms TTFA).
	fr.clk.AdvanceSamples(clock.MsToSamples(150))
	fr.s.PumpFrame()
	fr.s.PumpFrame()
	if len(fr.frames) != 2 {
		t.Fatalf("frames after filler = %d, want 2", len(fr.frames))
	}
	if fr.frames[0][0] != 42 || fr.frames[1][319] != 42 {
		t.Fatalf("unexpected filler PCM samples: %d, %d", fr.frames[0][0], fr.frames[1][319])
	}
	if fr.s.Stats().State != state.Speaking {
		t.Fatalf("state = %s, want Speaking during filler", fr.s.Stats().State)
	}

	// Filler queue is now empty, but real TTS is not done yet -> must stay Speaking.
	fr.s.PumpFrame()
	if fr.s.Stats().State != state.Speaking {
		t.Fatalf("state = %s, want Speaking while awaiting real TTS", fr.s.Stats().State)
	}

	// Verify filler_played structured log.
	logs := fr.logBuf.String()
	if !strings.Contains(logs, "msg=filler_played") || !strings.Contains(logs, "clip=hmm_let_me_check") || !strings.Contains(logs, "ttfa_ms=0") {
		t.Fatalf("missing filler_played log:\n%s", logs)
	}

	// Now real LLM & TTS arrive and complete the turn seamlessly.
	fr.llm.sink(provider.LLMChunk{Text: "Your balance is fifty dollars.", Final: true})
	fr.tts.sink(provider.TTSAudio{First: true, PCM: pcm(320, 99)})
	fr.tts.sink(provider.TTSAudio{Final: true})
	fr.s.PumpFrame() // plays real TTS frame
	fr.s.PumpFrame() // completes turn

	if len(fr.frames) != 3 || fr.frames[2][0] != 99 {
		t.Fatalf("real TTS frame not appended after filler: len=%d", len(fr.frames))
	}
	if fr.s.Stats().State != state.Listening {
		t.Fatalf("state = %s, want Listening after turn complete", fr.s.Stats().State)
	}
}

func TestFillerSkippedWhenTTSArrivesBeforeDelay(t *testing.T) {
	fm := NewFillerManager(map[string][]FillerClip{
		"zh-CN": {{Name: "zh_wait", PCM: pcm(640, 42)}},
	})
	fr := newFillerRig(t, "zh-CN", 800, fm, "")
	fr.speakAndCommit("帮我查一下订单")

	// Real LLM + TTS arrive after 200ms (< 800ms).
	fr.clk.AdvanceSamples(clock.MsToSamples(200))
	fr.llm.sink(provider.LLMChunk{Text: "好的，马上帮您查。", Final: true})
	fr.tts.sink(provider.TTSAudio{First: true, PCM: pcm(320, 77)})
	fr.tts.sink(provider.TTSAudio{Final: true})

	// Advance past 800ms — filler timer must have been stopped.
	fr.clk.AdvanceSamples(clock.MsToSamples(900))
	fr.s.PumpFrame()
	fr.s.PumpFrame()

	if len(fr.frames) != 1 || fr.frames[0][0] != 77 {
		t.Fatalf("expected only real TTS frame (77), got len=%d", len(fr.frames))
	}
	if strings.Contains(fr.logBuf.String(), "msg=filler_played") {
		t.Fatalf("filler_played should not fire when TTS arrived before delay:\n%s", fr.logBuf.String())
	}
}

func TestFillerCancelledOnLateContinuationAndClose(t *testing.T) {
	fm := NewFillerManager(map[string][]FillerClip{
		"en-US": {{Name: "en_wait", PCM: pcm(640, 42)}},
	})
	fr := newFillerRig(t, "en-US", 800, fm, "")
	fr.speakAndCommit("Check my order")

	// User speaks again before 800ms -> late continuation cancels filler timer.
	fr.clk.AdvanceSamples(clock.MsToSamples(300))
	fr.speechStart(fr.clk.NowSamples())
	fr.s.OnASR(provider.ASRResult{Text: "actually cancel it", Final: true})

	fr.clk.AdvanceSamples(clock.MsToSamples(900))
	fr.s.PumpFrame()
	if len(fr.frames) != 0 {
		t.Fatalf("filler played after late continuation: %d frames", len(fr.frames))
	}
	if strings.Contains(fr.logBuf.String(), "msg=filler_played") {
		t.Fatalf("unexpected filler_played after late continuation:\n%s", fr.logBuf.String())
	}
	fr.s.Close()
}

func TestFillerRespectsBargeInDuringPlayback(t *testing.T) {
	fm := NewFillerManager(map[string][]FillerClip{
		"en-US": {{Name: "long_filler", PCM: pcm(3200, 55)}}, // 200ms = 10 frames
	})
	fr := newFillerRig(t, "en-US", 400, fm, arbiter.BargeTwoStage)
	fr.speakAndCommit("What is the status?")

	// Trigger filler after 400ms.
	fr.clk.AdvanceSamples(clock.MsToSamples(450))
	fr.s.PumpFrame() // starts Speaking with filler audio
	if fr.s.Stats().State != state.Speaking {
		t.Fatalf("state = %s, want Speaking", fr.s.Stats().State)
	}

	// User barges in with substantive interruption during filler playback.
	now := fr.clk.NowSamples()
	fr.s.OnMicBlock(pcm(512, 8000))
	fr.s.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: now, PtsSamples: now})
	fr.clk.AdvanceSamples(clock.MsToSamples(96))
	fr.s.Tick()
	fr.s.OnASR(provider.ASRResult{Text: "actually cancel that request", Final: true})

	if fr.s.Stats().State != state.Listening {
		t.Fatalf("state = %s, want Listening after barge-in during filler", fr.s.Stats().State)
	}
	// Remaining filler PCM must be flushed.
	framesBefore := len(fr.frames)
	fr.s.PumpFrame()
	if len(fr.frames) != framesBefore {
		t.Fatalf("filler audio kept playing after barge-in: %d -> %d", framesBefore, len(fr.frames))
	}
	// Empty assistant reply must not pollute history.
	for _, msg := range fr.s.History() {
		if msg.Role == "assistant" {
			t.Fatalf("filler-only barge-in polluted assistant history: %+v", msg)
		}
	}
}

func TestFillerFailureDoesNotCountAnsweredOrPolluteHistory(t *testing.T) {
	fm := NewFillerManager(map[string][]FillerClip{
		"en-US": {{Name: "hmm_wait", PCM: pcm(640, 42)}}, // 2 frames = 40ms
	})
	fr := newFillerRig(t, "en-US", 400, fm, "")
	fr.speakAndCommit("Check my balance")

	// Trigger filler after 400ms (transitions to Speaking with filler PCM).
	fr.clk.AdvanceSamples(clock.MsToSamples(450))
	fr.s.PumpFrame() // plays 1st filler frame
	if fr.s.Stats().State != state.Speaking {
		t.Fatalf("state = %s, want Speaking during filler", fr.s.Stats().State)
	}

	// Upstream LLM fails before any real TTS audio arrives.
	fr.llm.sink(provider.LLMChunk{Err: errors.New("upstream timeout")})

	// Drain remaining filler frame and complete turn.
	fr.s.PumpFrame()
	fr.s.PumpFrame()

	st := fr.s.Stats()
	if st.State != state.Listening {
		t.Fatalf("state after filler+LLM failure = %s, want Listening", st.State)
	}
	if st.TurnsAnswered != 0 {
		t.Fatalf("TurnsAnswered = %d, want 0 when LLM failed after filler", st.TurnsAnswered)
	}
	if hist := fr.s.History(); len(hist) != 0 {
		t.Fatalf("history after filler+LLM failure = %+v, want empty rollback", hist)
	}
}

func TestTTSFailurePlaysErrorFallbackClipWithoutCountingTurn(t *testing.T) {
	fm := NewFillerManager(nil)
	fm.AddError("en-US", FillerClip{Name: "error_en_retry", PCM: pcm(640, 88)}) // 2 frames = 40ms

	fr := newFillerRig(t, "en-US", 800, fm, "")
	fr.speakAndCommit("Tell me a joke")

	// LLM responds, then TTS fails before sending any audio.
	fr.llm.sink(provider.LLMChunk{Text: "Why did the chicken cross the road?", Final: true})
	fr.tts.sink(provider.TTSAudio{Err: errors.New("tts websocket reset")})

	// PumpFrame should play the cached error fallback clip instead of dead air.
	fr.s.PumpFrame()
	fr.s.PumpFrame()
	if len(fr.frames) != 2 || fr.frames[0][0] != 88 || fr.frames[1][319] != 88 {
		t.Fatalf("expected 2 error fallback frames (val=88), got len=%d", len(fr.frames))
	}
	// Complete turn after fallback clip finishes.
	fr.s.PumpFrame()

	st := fr.s.Stats()
	if st.State != state.Listening {
		t.Fatalf("state after error fallback = %s, want Listening", st.State)
	}
	if st.TurnsAnswered != 0 {
		t.Fatalf("TurnsAnswered = %d, want 0 after error fallback", st.TurnsAnswered)
	}
	if hist := fr.s.History(); len(hist) != 0 {
		t.Fatalf("history after error fallback = %+v, want empty rollback", hist)
	}
	if !strings.Contains(fr.logBuf.String(), "msg=error_fallback_played") {
		t.Fatalf("expected error_fallback_played in logs:\n%s", fr.logBuf.String())
	}
}

func TestParseFillerFilename(t *testing.T) {
	cases := []struct {
		name    string
		isError bool
		lang    string
		stem    string
	}{
		{name: "error_zh-CN.wav", isError: true, lang: "zh-CN", stem: "error_zh-CN"},
		{name: "error_en-US_retry.wav", isError: true, lang: "en-US", stem: "error_en-US_retry"},
		{name: "ERROR_fr.wav", isError: true, lang: "fr", stem: "ERROR_fr"},
		{name: "error_.wav", isError: true, lang: "default", stem: "error_"},
		{name: "zh-CN_check.wav", isError: false, lang: "zh-CN", stem: "zh-CN_check"},
		{name: "default.wav", isError: false, lang: "default", stem: "default"},
	}
	for _, tc := range cases {
		gotErr, gotLang, gotStem := parseFillerFilename(tc.name)
		if gotErr != tc.isError || gotLang != tc.lang || gotStem != tc.stem {
			t.Errorf("parseFillerFilename(%q) = (%v, %q, %q), want (%v, %q, %q)",
				tc.name, gotErr, gotLang, gotStem, tc.isError, tc.lang, tc.stem)
		}
	}
}
