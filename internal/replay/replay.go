// Package replay runs one audio file through the Phase-0 kernel (re-framer ->
// raw ring -> VAD -> endpoint policy -> session with mock providers) and
// returns the event timeline. It is the open-loop "WAV replay" input of
// design section 3 and the engine behind cmd/replay.
package replay

import (
	"fmt"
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

	tl := telemetry.NewTimeline()
	p := cfg.Providers
	sess := session.New(session.Deps{
		ID: opt.SessionID, Clock: clk, Cfg: cfg,
		Policy: arbiter.NewFixed(clock.MsToSamples(int64(cfg.Endpoint.FixedSilenceMs))),
		ASR:    provider.NewNullASR(),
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
		vad.NewEnergyModel(cfg.VAD.EnergyCenterDB, cfg.VAD.EnergySlopeDB),
		vad.Config{PosThreshold: cfg.VAD.PosThreshold, NegThreshold: cfg.VAD.NegThreshold, MinSilenceMs: cfg.VAD.MinSilenceMs},
	)
	ring := audio.NewRing(audio.RawRingSamples, 0) // raw branch is always kept (design 4.1 item 5)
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
		batch[0] = vad.Block{Session: opt.SessionID, PtsSamples: pts, Samples: block}
		sess.OnVAD(eng.ProcessTick(batch)[0])
		sess.Tick()
	}

	pktSamples := opt.PacketMs * audio.SampleRate / 1000
	total := len(samples) + opt.TailMs*audio.SampleRate/1000
	buf := make([]int16, pktSamples)
	for off := 0; off < total; off += pktSamples {
		// The stream is exactly `total` samples regardless of packet size, so
		// packetization can never change the timeline.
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
		_ = rf.Push(int64(off), pkt, onBlock) // contiguous by construction; counted in rf.Discontinuities
	}
	// Let any provider timers still pending (reply playout) run out.
	if vclk != nil {
		vclk.Advance(time.Duration(cfg.Providers.MockReplyDurationMs+1000) * time.Millisecond)
	}
	sess.Close()
	return &Result{Events: tl.Events(), Discontinuities: rf.Discontinuities}, nil
}
