// Package replay runs one audio file through the kernel (re-framer ->
// raw ring -> VAD -> endpoint policy -> session with mock providers) and
// returns the event timeline. It is the open-loop "WAV replay" input of
// design section 3 and the engine behind cmd/replay.
package replay

import (
	"context"
	"fmt"
	"io"
	"time"

	"github.com/sayhi-captain/voxflow/internal/arbiter"
	"github.com/sayhi-captain/voxflow/internal/audio"
	"github.com/sayhi-captain/voxflow/internal/clock"
	"github.com/sayhi-captain/voxflow/internal/experiment"
	"github.com/sayhi-captain/voxflow/internal/provider"
	"github.com/sayhi-captain/voxflow/internal/session"
	"github.com/sayhi-captain/voxflow/internal/telemetry"
	"github.com/sayhi-captain/voxflow/internal/vad"
)

// Options tune a replay run.
type Options struct {
	// PacketMs is the ingress packet size fed to the re-framer (default 20).
	PacketMs int
	// TailMs of digital silence appended so a trailing turn can finish
	// (default 3000, enough for the 500 ms policy plus the reply start).
	TailMs int
	// Realtime paces the file at wall-clock speed instead of virtual time.
	Realtime bool
	// SessionID labels events (default 1).
	SessionID uint32
	Manifest  *telemetry.Manifest
	// ASREvents, when non-empty, feeds deterministic timestamped transcripts
	// via ReplayASR so dynamic_lexical and text-arm dynamic_prob receive text.
	ASREvents []ASREvent
	// VADStrategy overrides the VAD model ("energy" | "silero"; default "energy").
	VADStrategy     string
	SileroModelPath string
	// Predictor, if set, is wired into session.Deps.Predictor for dynamic_prob runs.
	// When PredictorFactory is also set, PredictorFactory takes precedence so the
	// predictor can bind to the replay run's clock.
	Predictor        provider.TurnPredictor
	PredictorFactory func(clk clock.Clock) provider.TurnPredictor
	// Backchannel, if set, is wired into session.Deps.Backchannel for Phase 2 duplex runs.
	Backchannel provider.BackchannelClassifier
	// BargeCfg overrides cfg.Barge when non-zero.
	BargeCfg arbiter.BargeConfig
	// Classifier optionally supplies a caller-configured TurnClassifier for replay.
	Classifier arbiter.TurnClassifier
	// RequireText mirrors live-call session.Deps.RequireText (enables the 450 ms
	// audio-text freshness barrier and requires non-empty ASR before committing).
	RequireText bool
}

// Result is one run's output.
type Result struct {
	Events []telemetry.Event
	// Discontinuities seen by the re-framer; non-zero means the run is degraded.
	Discontinuities int
}

// Run replays samples (16 kHz mono) under cfg.
func Run(cfg experiment.Config, samples []int16, opt Options) (*Result, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	if opt.PacketMs == 0 {
		opt.PacketMs = 20
	}
	if opt.TailMs == 0 {
		opt.TailMs = 3000
	}
	if opt.SessionID == 0 {
		opt.SessionID = 1
	}
	if opt.PacketMs <= 0 || opt.TailMs < 0 {
		return nil, fmt.Errorf("replay: bad options %+v", opt)
	}

	var (
		clk  clock.Clock
		vclk *clock.Virtual
		rclk *clock.Real
	)
	if opt.Realtime {
		rclk = clock.NewReal()
		clk = rclk
	} else {
		vclk = clock.NewVirtual()
		clk = vclk
	}

	policy, err := buildEndpointPolicy(cfg, opt.Classifier)
	if err != nil {
		return nil, err
	}

	vadModel, err := vad.NewModelWithSilero(opt.VADStrategy, vad.EnergyConfig{
		CenterDB: cfg.VAD.EnergyCenterDB,
		SlopeDB:  cfg.VAD.EnergySlopeDB,
	}, vad.SileroConfig{
		ModelPath: opt.SileroModelPath,
	})
	if err != nil {
		return nil, err
	}
	if closer, ok := vadModel.(io.Closer); ok {
		defer func() { _ = closer.Close() }()
	}

	ring := audio.NewRing(audio.RawRingSamples, 0) // raw branch is always kept (design 4.1 item 5)
	predictor := opt.Predictor
	if opt.PredictorFactory != nil {
		predictor = opt.PredictorFactory(clk)
	} else if vclk != nil && predictor != nil {
		if sp, ok := predictor.(syncTurnPredictor); ok {
			predictor = virtualSyncPredictor{sp: sp, clk: vclk}
		}
	}

	var (
		asr       provider.StreamingASR = provider.NewNullASR()
		replayASR *ReplayASR
	)
	if len(opt.ASREvents) > 0 {
		replayASR = NewReplayASR(opt.ASREvents)
		asr = replayASR
	}

	bc := opt.Backchannel
	if vclk != nil && bc != nil {
		if sbc, ok := bc.(syncBackchannelClassifier); ok {
			bc = virtualSyncBackchannel{sbc: sbc, clk: vclk}
		}
	}

	tl := telemetry.NewTimeline()
	p := cfg.Providers
	sess := session.New(session.Deps{
		ID: opt.SessionID, Clock: clk, Cfg: cfg,
		Policy:      policy,
		ASR:         asr,
		Predictor:   predictor,
		Backchannel: bc,
		BargeCfg:    opt.BargeCfg,
		Language:    cfg.Language,
		RequireText: opt.RequireText,
		RawAudio: func(maxSamples int) []int16 {
			if maxSamples <= 0 {
				return nil
			}
			buf := make([]int16, maxSamples)
			n, _ := ring.ReadLast(buf)
			return buf[:n]
		},
		LLM: &provider.MockLLM{
			Clock: clk, FirstChunkIn: time.Duration(p.MockLLMFirstChunkMs) * time.Millisecond, Reply: "mock reply",
		},
		TTS: &provider.MockTTS{
			Clock: clk, TTFB: time.Duration(p.MockTTSFirstAudioMs) * time.Millisecond, ReplyDurMs: p.MockReplyDurationMs,
		},
		Rec: tl,
	})
	sess.Start(opt.Manifest)

	eng := vad.NewEngine(
		vadModel,
		vad.Config{PosThreshold: cfg.VAD.PosThreshold, NegThreshold: cfg.VAD.NegThreshold, MinSilenceMs: cfg.VAD.MinSilenceMs, MinSpeechMs: cfg.VAD.MinSpeechMs},
	)
	defer eng.Release(opt.SessionID)
	rf := audio.NewReframer(audio.VADBlock)
	batch := make([]vad.Block, 1)

	onBlock := func(pts int64, block []int16) {
		ring.Write(block)
		end := pts + audio.VADBlock
		if opt.Realtime {
			if d := clock.SamplesToDuration(end) - rclk.Now(); d > 0 {
				time.Sleep(d)
			}
		} else {
			vclk.AdvanceToSamples(end) // fire provider timers due before this block's end
		}
		if replayASR != nil {
			for _, res := range replayASR.PopDue(end) {
				sess.OnASR(res)
			}
		}
		sess.OnMicBlock(block)
		batch[0] = vad.Block{Session: opt.SessionID, PtsSamples: pts, Samples: block}
		sess.OnVAD(eng.ProcessTick(batch)[0])
		sess.Tick()
	}

	pktSamples := opt.PacketMs * audio.SampleRate / 1000
	total := len(samples) + opt.TailMs*audio.SampleRate/1000
	buf := make([]int16, pktSamples)
	for off := 0; off < total; off += pktSamples {
		n := pktSamples
		if rest := total - off; rest < n {
			n = rest
		}
		pkt := buf[:n]
		for i := range pkt {
			if k := off + i; k < len(samples) {
				pkt[i] = samples[k]
			} else {
				pkt[i] = 0 // tail silence
			}
		}
		_ = rf.Push(int64(off), pkt, onBlock)
	}
	if vclk != nil {
		vclk.Advance(time.Duration(cfg.Providers.MockReplyDurationMs+1000) * time.Millisecond)
	}
	sess.Close()
	return &Result{Events: tl.Events(), Discontinuities: rf.Discontinuities}, nil
}

type syncTurnPredictor interface {
	PredictTurnSync(context.Context, provider.TurnRequest) provider.TurnResult
}

// virtualSyncPredictor executes synchronous RPCs inline during virtual-clock
// replay and schedules callbacks on the virtual clock so runs stay deterministic.
type virtualSyncPredictor struct {
	sp  syncTurnPredictor
	clk clock.Clock
}

func (p virtualSyncPredictor) PredictTurn(ctx context.Context, req provider.TurnRequest, sink func(provider.TurnResult)) error {
	res := p.sp.PredictTurnSync(ctx, req)
	if ctx.Err() != nil {
		return nil
	}
	delay := time.Duration(res.InferMs+res.QueueMs) * time.Millisecond
	t := p.clk.AfterFunc(delay, func() {
		if ctx.Err() == nil {
			sink(res)
		}
	})
	context.AfterFunc(ctx, func() { t.Stop() })
	return nil
}

type syncBackchannelClassifier interface {
	ClassifyBackchannelSync(context.Context, provider.BackchannelRequest) provider.BackchannelResult
}

type virtualSyncBackchannel struct {
	sbc syncBackchannelClassifier
	clk clock.Clock
}

func (b virtualSyncBackchannel) ClassifyBackchannel(ctx context.Context, req provider.BackchannelRequest, sink func(provider.BackchannelResult)) error {
	res := b.sbc.ClassifyBackchannelSync(ctx, req)
	if ctx.Err() != nil {
		return nil
	}
	delay := time.Duration(res.InferMs) * time.Millisecond
	t := b.clk.AfterFunc(delay, func() {
		if ctx.Err() == nil {
			sink(res)
		}
	})
	context.AfterFunc(ctx, func() { t.Stop() })
	return nil
}

func buildEndpointPolicy(cfg experiment.Config, clf arbiter.TurnClassifier) (arbiter.Endpoint, error) {
	return arbiter.NewEndpoint(arbiter.EndpointConfig{
		Strategy:          cfg.Endpoint.Arm,
		BaseSamples:       clock.MsToSamples(int64(cfg.Endpoint.FixedSilenceMs)),
		HesitationSamples: clock.MsToSamples(int64(cfg.Endpoint.WMaxMs)),
		TerminalSamples:   clock.MsToSamples(int64(cfg.Endpoint.WMinMs)),
		WMinSamples:       clock.MsToSamples(int64(cfg.Endpoint.WMinMs)),
		WMaxSamples:       clock.MsToSamples(int64(cfg.Endpoint.WMaxMs)),
		WMaxDigitSamples:  clock.MsToSamples(int64(cfg.Endpoint.WMaxDigitMs)),
		PHi:               cfg.Endpoint.PHi,
		PLo:               cfg.Endpoint.PLo,
		Classifier:        clf,
	})
}
