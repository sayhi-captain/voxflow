package live

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"io"
	"log/slog"
	"strings"
	"sync"
	"time"

	"github.com/sayhi-captain/voxflow/internal/audio"
	"github.com/sayhi-captain/voxflow/internal/clock"
	"github.com/sayhi-captain/voxflow/internal/experiment"
	"github.com/sayhi-captain/voxflow/internal/session"
	"github.com/sayhi-captain/voxflow/internal/vad"
)

// callIngester feeds one call's microphone audio through the re-framer into
// VAD, the raw ring and the session, and handles control messages.
type callIngester struct {
	srv     *Server
	send    func(v any)
	sess    *session.Session
	asr     *switchableASR
	curLang string
	clk     *clock.Anchored
	log     *slog.Logger

	vadModel vad.Model
	eng      *vad.TickEngine
	rf       *audio.Reframer
	ring     *audio.Ring
	ringMu   *sync.Mutex
	batch    []vad.Block
	pts      int64

	pcmBytes        []byte
	silenceBuf      []byte
	silenceSamples  []int16
	asrReconnects   int
	reconnectingASR bool
}

func (in *callIngester) initVAD(cfg experiment.Config) error {
	var m vad.Model
	if in.srv.cfg.NewVADModel != nil {
		var err error
		if m, err = in.srv.cfg.NewVADModel(); err != nil {
			return err
		}
	} else {
		m = vad.NewEnergyModel(cfg.VAD.EnergyCenterDB, cfg.VAD.EnergySlopeDB)
	}
	in.vadModel = m
	in.eng = vad.NewEngine(m, vad.Config{
		PosThreshold: cfg.VAD.PosThreshold, NegThreshold: cfg.VAD.NegThreshold,
		MinSilenceMs: cfg.VAD.MinSilenceMs, MinSpeechMs: cfg.VAD.MinSpeechMs,
	})
	in.rf = audio.NewReframer(audio.VADBlock)
	if in.ring == nil {
		in.ring = audio.NewRing(audio.RawRingSamples, 0) // raw branch (design 4.1 item 5)
	}
	in.batch = make([]vad.Block, 1)
	return nil
}

func (in *callIngester) closeVAD() {
	if in.eng != nil {
		in.eng.Release(0)
	}
	if c, ok := in.vadModel.(io.Closer); ok {
		_ = c.Close()
	}
}

func (in *callIngester) onBlock(blockPts int64, block []int16) {
	in.ringMu.Lock()
	in.ring.Write(block)
	in.ringMu.Unlock()
	in.sess.OnMicBlock(block)
	in.batch[0] = vad.Block{Session: 0, PtsSamples: blockPts, Samples: block}
	in.sess.OnVAD(in.eng.ProcessTick(in.batch)[0])
	in.sess.Tick()
}

// feed ingests one decoded 16 kHz packet.
func (in *callIngester) feed(ctx context.Context, samples []int16) error {
	if len(samples) == 0 {
		return nil
	}
	need := len(samples) * 2
	if cap(in.pcmBytes) < need {
		in.pcmBytes = make([]byte, need)
	}
	data := in.pcmBytes[:need]
	for i, v := range samples {
		binary.LittleEndian.PutUint16(data[2*i:], uint16(v))
	}
	asrData, vadSamples := in.muteWhileSpeaking(data, samples)
	if err := in.asr.Push(asrData, in.pts); err != nil {
		in.log.LogAttrs(ctx, slog.LevelWarn, "asr_write_failed", slog.String("err", err.Error()))
		if rErr := in.reconnectASR(ctx, asrData, in.pts); rErr != nil {
			in.send(map[string]string{"type": "error", "message": "speech recognition connection lost"})
			return rErr
		}
	}
	in.clk.Anchor(in.pts + int64(len(samples))) // stream time = end of this packet
	_ = in.rf.Push(in.pts, vadSamples, in.onBlock)
	in.pts += int64(len(samples))
	return nil
}

const (
	maxASRReconnectAttempts = 3
	asrReplayWindowSamples  = 8000 // 500 ms @ 16 kHz
)

// reconnectASR attempts bounded redial + ring-buffer audio replay via
// switchableASR.Swap when the active streaming ASR connection drops mid-call.
func (in *callIngester) reconnectASR(ctx context.Context, currentPacket []byte, currentPts int64) error {
	if in.reconnectingASR {
		return context.Canceled
	}
	in.reconnectingASR = true
	defer func() { in.reconnectingASR = false }()

	backoffs := [maxASRReconnectAttempts]time.Duration{
		100 * time.Millisecond,
		300 * time.Millisecond,
		700 * time.Millisecond,
	}
	var lastErr error
	for attempt := 0; attempt < maxASRReconnectAttempts; attempt++ {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if attempt > 0 {
			timer := time.NewTimer(backoffs[attempt])
			select {
			case <-timer.C:
			case <-ctx.Done():
				timer.Stop()
				return ctx.Err()
			}
		}
		dialCtx, dialCancel := context.WithTimeout(ctx, 5*time.Second)
		nextASR, err := in.srv.openASR(dialCtx, in.curLang)
		dialCancel()
		if err != nil {
			lastErr = err
			in.log.LogAttrs(ctx, slog.LevelWarn, "asr_reconnect_attempt_failed",
				slog.Int("attempt", attempt+1),
				slog.String("language", in.curLang),
				slog.String("err", err.Error()),
			)
			continue
		}
		in.asr.Swap(nextASR)
		in.asrReconnects++

		// Replay the last <=500 ms of raw audio from the ring buffer so speech
		// in progress across the socket drop is not lost.
		var replay []int16
		if in.ring != nil && in.ringMu != nil {
			buf := make([]int16, asrReplayWindowSamples)
			in.ringMu.Lock()
			n, _ := in.ring.ReadLast(buf)
			in.ringMu.Unlock()
			replay = buf[:n]
		}
		replayStartPts := currentPts - int64(len(replay))
		if replayStartPts < 0 {
			replayStartPts = 0
		}
		if len(replay) > 0 {
			replayBytes := make([]byte, len(replay)*2)
			for i, v := range replay {
				binary.LittleEndian.PutUint16(replayBytes[2*i:], uint16(v))
			}
			if err := in.asr.Push(replayBytes, replayStartPts); err != nil {
				lastErr = err
				continue
			}
		}
		if len(currentPacket) > 0 {
			if err := in.asr.Push(currentPacket, currentPts); err != nil {
				lastErr = err
				continue
			}
		}
		in.log.LogAttrs(ctx, slog.LevelInfo, "asr_reconnected",
			slog.Int("attempt", attempt+1),
			slog.Int("total_reconnects", in.asrReconnects),
			slog.Int("replayed_samples", len(replay)),
			slog.String("language", in.curLang),
		)
		return nil
	}
	return lastErr
}

func (in *callIngester) muteWhileSpeaking(data []byte, samples []int16) ([]byte, []int16) {
	if !in.sess.IsSpeaking() || in.sess.IsBargeInEnabled() {
		return data, samples
	}
	// Half-duplex fallback (barge-in disabled): send silence to ASR and VAD
	// while agent audio is playing so speaker echo never triggers turns.
	if len(in.silenceBuf) < len(data) {
		in.silenceBuf = make([]byte, len(data))
	}
	if len(in.silenceSamples) < len(samples) {
		in.silenceSamples = make([]int16, len(samples))
	}
	return in.silenceBuf[:len(data)], in.silenceSamples[:len(samples)]
}

// handleControl processes one JSON control message; it returns true on hangup.
func (in *callIngester) handleControl(ctx context.Context, data []byte) bool {
	var m struct {
		Type          string `json:"type"`
		Language      string `json:"language"`
		MicHz         int    `json:"mic_hz"`
		PlayHz        int    `json:"play_hz"`
		AEC           bool   `json:"aec"`
		NS            bool   `json:"ns"`
		AGC           bool   `json:"agc"`
		Resampler     string `json:"resampler"`
		GenID         uint64 `json:"gen_id"`
		PlayedSamples int64  `json:"played_samples"`
		SampleRate    int    `json:"sample_rate"`
	}
	if json.Unmarshal(data, &m) != nil {
		return false
	}
	switch m.Type {
	case "hangup":
		return true
	case "playout_ack":
		in.sess.OnPlayoutAck(m.GenID, normalizePlayoutAckSamples(m.PlayedSamples, m.SampleRate))
	case "client_meta":
		in.log.LogAttrs(ctx, slog.LevelInfo, "client_meta",
			slog.Int("mic_hz", m.MicHz), slog.Int("play_hz", m.PlayHz),
			slog.Bool("aec", m.AEC), slog.Bool("ns", m.NS), slog.Bool("agc", m.AGC),
			slog.String("resampler", m.Resampler),
		)
	case "set_language":
		in.switchLanguage(ctx, strings.TrimSpace(m.Language))
	}
	return false
}

func normalizePlayoutAckSamples(played int64, sampleRate int) int64 {
	if sampleRate > 0 && sampleRate != audio.SampleRate {
		return played * audio.SampleRate / int64(sampleRate)
	}
	return played
}

func (in *callIngester) switchLanguage(ctx context.Context, nextLang string) {
	if !isValidLanguage(nextLang) {
		in.send(map[string]string{"type": "error", "message": "invalid language: " + nextLang})
		return
	}
	if nextLang == in.curLang {
		in.send(map[string]string{"type": "language", "language": in.curLang})
		return
	}
	dialCtx, dialCancel := context.WithTimeout(ctx, 10*time.Second)
	nextASR, err := in.srv.openASR(dialCtx, nextLang)
	dialCancel()
	if err != nil {
		in.log.LogAttrs(ctx, slog.LevelWarn, "asr_language_switch_failed",
			slog.String("language", nextLang), slog.String("err", err.Error()))
		in.send(map[string]string{"type": "error", "message": "failed to switch language: " + err.Error()})
		return
	}
	in.asr.Swap(nextASR)
	in.sess.SetLanguage(nextLang)
	in.curLang = nextLang
	in.log.LogAttrs(ctx, slog.LevelInfo, "language_switched", slog.String("language", in.curLang))
	in.send(map[string]string{"type": "language", "language": in.curLang})
}
