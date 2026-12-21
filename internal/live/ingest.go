package live

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"io"
	"log/slog"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/sayhi-captain/voxflow/internal/audio"
	"github.com/sayhi-captain/voxflow/internal/clock"
	"github.com/sayhi-captain/voxflow/internal/experiment"
	"github.com/sayhi-captain/voxflow/internal/session"
	"github.com/sayhi-captain/voxflow/internal/vad"
)

const (
	maxASRReconnectAttempts = 3
	asrReplayPreDropSamples = 8000  // 500 ms @ 16 kHz before drop
	asrReplayMaxSamples     = 48000 // 3000 ms @ 16 kHz max replay covering background redial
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
	curPts   atomic.Int64

	// asrRing buffers every ingested PCM sample contiguously before reframing
	// so background ASR reconnects replay audio without losing the up-to-32ms
	// reframer tail or stalling VAD/session timers.
	asrRing   *audio.Ring
	asrRingMu sync.Mutex

	pcmBytes       []byte
	silenceBuf     []byte
	silenceSamples []int16

	asrRecMu        sync.Mutex
	asrReconnects   int
	reconnectingASR bool
	asrReconnectErr error
	asrDropPts      int64
	asrRecWg        sync.WaitGroup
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
	if in.asrRing == nil {
		in.asrRing = audio.NewRing(asrReplayMaxSamples, 0)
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

// feed ingests one decoded 16 kHz packet without blocking on ASR reconnects.
func (in *callIngester) feed(ctx context.Context, samples []int16) error {
	if len(samples) == 0 {
		return nil
	}
	if err := in.asrReconnectFailure(); err != nil {
		return err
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

	// Buffer every raw sample contiguously before reframing so ASR replay never
	// misses up to 32 ms of un-reframed tail audio.
	if in.asrRing != nil {
		in.asrRingMu.Lock()
		in.asrRing.Write(vadSamples)
		in.asrRingMu.Unlock()
	}

	// Always advance stream clock, VAD, and session timers even while ASR is
	// reconnecting in the background.
	nextPts := in.pts + int64(len(samples))
	in.clk.Anchor(nextPts)
	if in.rf != nil {
		_ = in.rf.Push(in.pts, vadSamples, in.onBlock)
	}

	if !in.isReconnectingASR() {
		if err := in.asr.Push(asrData, in.pts); err != nil {
			in.log.LogAttrs(ctx, slog.LevelWarn, "asr_write_failed", slog.String("err", err.Error()))
			in.triggerASRReconnect(ctx)
		}
	}

	in.pts = nextPts
	in.curPts.Store(nextPts)
	return nil
}

func (in *callIngester) isReconnectingASR() bool {
	in.asrRecMu.Lock()
	v := in.reconnectingASR
	in.asrRecMu.Unlock()
	return v
}

func (in *callIngester) asrReconnectFailure() error {
	in.asrRecMu.Lock()
	err := in.asrReconnectErr
	in.asrRecMu.Unlock()
	return err
}

func (in *callIngester) currentLang() string {
	in.asrRecMu.Lock()
	l := in.curLang
	in.asrRecMu.Unlock()
	return l
}

// triggerASRReconnect launches a background ASR redial + audio replay without
// stalling feed(), VAD, or session timers. Safe to call from both feed() (on
// write error) and switchableASR's onDisconnect callback (on Results close).
func (in *callIngester) triggerASRReconnect(ctx context.Context) {
	if ctx.Err() != nil {
		return
	}
	in.asrRecMu.Lock()
	if in.reconnectingASR || in.asrReconnectErr != nil {
		in.asrRecMu.Unlock()
		return
	}
	in.reconnectingASR = true
	in.asrDropPts = in.curPts.Load()
	in.asrRecWg.Add(1)
	in.asrRecMu.Unlock()

	go in.runASRReconnect(ctx)
}

// waitASRReconnect waits for any in-flight background ASR reconnect goroutine
// to exit during call teardown.
func (in *callIngester) waitASRReconnect() {
	in.asrRecWg.Wait()
}

func (in *callIngester) readReplaySamples(dropPts int64) ([]int16, int64) {
	cur := in.curPts.Load()
	want := int(cur-dropPts) + asrReplayPreDropSamples
	if want < asrReplayPreDropSamples {
		want = asrReplayPreDropSamples
	}
	if want > asrReplayMaxSamples {
		want = asrReplayMaxSamples
	}
	buf := make([]int16, want)
	var n int
	if in.asrRing != nil {
		in.asrRingMu.Lock()
		n, _ = in.asrRing.ReadLast(buf)
		in.asrRingMu.Unlock()
	} else if in.ring != nil && in.ringMu != nil {
		in.ringMu.Lock()
		n, _ = in.ring.ReadLast(buf)
		in.ringMu.Unlock()
	}
	replay := buf[:n]
	startPts := cur - int64(len(replay))
	if startPts < 0 {
		startPts = 0
	}
	return replay, startPts
}

func (in *callIngester) runASRReconnect(ctx context.Context) {
	defer in.asrRecWg.Done()

	in.asrRecMu.Lock()
	dropPts := in.asrDropPts
	in.asrRecMu.Unlock()

	backoffs := [maxASRReconnectAttempts]time.Duration{
		100 * time.Millisecond,
		300 * time.Millisecond,
		700 * time.Millisecond,
	}

	var lastErr error
	for attempt := 0; attempt < maxASRReconnectAttempts; attempt++ {
		if err := waitReconnectBackoff(ctx, backoffs[attempt], attempt > 0); err != nil {
			in.finishASRReconnect(nil, false, attempt, 0, err)
			return
		}
		cand, replayed, lang, err := in.dialAndReplayASR(ctx, in.srv.openASR, dropPts)
		if err == nil {
			in.finishASRReconnect(cand, false, attempt+1, replayed, nil)
			return
		}
		lastErr = err
		in.log.LogAttrs(ctx, slog.LevelWarn, "asr_reconnect_attempt_failed",
			slog.Int("attempt", attempt+1),
			slog.String("language", lang),
			slog.String("err", err.Error()),
		)
	}

	// Primary provider exhausted: try optional fallback ASR provider if configured.
	if in.srv.hasFallbackASR() && ctx.Err() == nil {
		cand, replayed, lang, err := in.dialAndReplayASR(ctx, in.srv.openFallbackASR, dropPts)
		if err == nil {
			in.finishASRReconnect(cand, true, maxASRReconnectAttempts+1, replayed, nil)
			return
		}
		lastErr = err
		in.log.LogAttrs(ctx, slog.LevelWarn, "asr_fallback_dial_failed",
			slog.String("language", lang),
			slog.String("err", err.Error()),
		)
	}

	in.finishASRReconnect(nil, false, maxASRReconnectAttempts, 0, lastErr)
}

func waitReconnectBackoff(ctx context.Context, d time.Duration, wait bool) error {
	if ctx.Err() != nil {
		return ctx.Err()
	}
	if !wait {
		return nil
	}
	timer := time.NewTimer(d)
	select {
	case <-timer.C:
		return nil
	case <-ctx.Done():
		timer.Stop()
		return ctx.Err()
	}
}

func (in *callIngester) dialAndReplayASR(
	ctx context.Context,
	open func(context.Context, string) (ASR, error),
	dropPts int64,
) (ASR, int, string, error) {
	lang := in.currentLang()
	dialCtx, dialCancel := context.WithTimeout(ctx, 5*time.Second)
	cand, err := open(dialCtx, lang)
	dialCancel()
	if err != nil {
		return nil, 0, lang, err
	}
	replay, replayStartPts := in.readReplaySamples(dropPts)
	if len(replay) > 0 {
		replayBytes := make([]byte, len(replay)*2)
		for i, v := range replay {
			binary.LittleEndian.PutUint16(replayBytes[2*i:], uint16(v))
		}
		if err := cand.Push(replayBytes, replayStartPts); err != nil {
			_ = cand.Close()
			return nil, 0, lang, err
		}
	}
	return cand, len(replay), lang, nil
}

func (in *callIngester) finishASRReconnect(nextASR ASR, fallback bool, attempt, replayed int, err error) {
	if err == nil && nextASR != nil {
		in.asr.Swap(nextASR)
		in.asrRecMu.Lock()
		in.asrReconnects++
		total := in.asrReconnects
		lang := in.curLang
		in.reconnectingASR = false
		in.asrRecMu.Unlock()
		in.log.LogAttrs(context.Background(), slog.LevelInfo, "asr_reconnected",
			slog.Int("attempt", attempt),
			slog.Int("total_reconnects", total),
			slog.Int("replayed_samples", replayed),
			slog.Bool("provider_fallback", fallback),
			slog.String("language", lang),
		)
		return
	}

	in.asrRecMu.Lock()
	in.reconnectingASR = false
	if err != nil && err != context.Canceled {
		in.asrReconnectErr = err
	}
	in.asrRecMu.Unlock()

	if err != nil && err != context.Canceled && in.send != nil {
		in.send(map[string]string{"type": "error", "message": "speech recognition connection lost"})
	}
}

func (in *callIngester) muteWhileSpeaking(data []byte, samples []int16) ([]byte, []int16) {
	if in.sess == nil || !in.sess.IsSpeaking() || in.sess.IsBargeInEnabled() {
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
	if nextLang == in.currentLang() {
		in.send(map[string]string{"type": "language", "language": nextLang})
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
	in.asrRecMu.Lock()
	in.curLang = nextLang
	in.asrRecMu.Unlock()
	in.log.LogAttrs(ctx, slog.LevelInfo, "language_switched", slog.String("language", nextLang))
	in.send(map[string]string{"type": "language", "language": nextLang})
}
