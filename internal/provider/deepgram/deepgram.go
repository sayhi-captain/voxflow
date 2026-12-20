// Package deepgram implements provider.StreamingASR over Deepgram's live
// WebSocket API (wss://api.deepgram.com/v1/listen): raw linear16 PCM in,
// interim and final Results out, and the Finalize control message used by the
// kernel at t_trigger so a final transcript is ready by commit.
package deepgram

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"strconv"
	"sync"
	"sync/atomic"

	"github.com/sayhi-captain/voxflow/internal/clock"
	"github.com/sayhi-captain/voxflow/internal/provider"
	"github.com/sayhi-captain/voxflow/internal/ws"
)

const DefaultURL = "wss://api.deepgram.com/v1/listen"

// Config selects the model and endpoint. APIKey is required.
type Config struct {
	APIKey        string
	Model         string // default "nova-3"
	Language      string // default "en-US"
	URL           string // default DefaultURL (override in tests)
	EndpointingMs int    // optional Deepgram utterance endpointing in ms (default 150)
}

// ASR is one streaming recognition session (one per call).
type ASR struct {
	conn    *ws.Conn
	results chan provider.ASRResult

	mu     sync.Mutex
	err    error
	closed atomic.Bool
	done   chan struct{}
}

var _ provider.StreamingASR = (*ASR)(nil)

// Dial opens the stream for 16 kHz mono PCM16 audio.
func Dial(ctx context.Context, cfg Config) (*ASR, error) {
	if cfg.APIKey == "" {
		return nil, errors.New("deepgram: APIKey is required")
	}
	if cfg.Model == "" {
		cfg.Model = "nova-3"
	}
	if cfg.Language == "" {
		cfg.Language = "en-US"
	}
	if cfg.URL == "" {
		cfg.URL = DefaultURL
	}
	q := url.Values{}
	q.Set("model", cfg.Model)
	q.Set("language", cfg.Language)
	q.Set("encoding", "linear16")
	q.Set("sample_rate", strconv.Itoa(clock.SampleRate))
	q.Set("channels", "1")
	q.Set("interim_results", "true")
	q.Set("smart_format", "true")
	epMs := cfg.EndpointingMs
	if epMs <= 0 {
		epMs = 150
	}
	q.Set("no_delay", "true")
	q.Set("endpointing", strconv.Itoa(epMs))
	h := http.Header{}
	h.Set("Authorization", "Token "+cfg.APIKey)
	conn, err := ws.Dial(ctx, cfg.URL+"?"+q.Encode(), h)
	if err != nil {
		return nil, fmt.Errorf("deepgram: %w", err)
	}
	a := &ASR{conn: conn, results: make(chan provider.ASRResult, 256), done: make(chan struct{})}
	go a.readLoop()
	return a, nil
}

// Push sends raw PCM16 little-endian audio. ptsSamples is unused by the wire
// protocol (Deepgram times audio by position in the stream).
func (a *ASR) Push(pcm []byte, _ int64) error { return a.conn.WriteBinary(pcm) }

// Finalize asks Deepgram to flush buffered audio into a final result.
func (a *ASR) Finalize(context.Context) error {
	return a.conn.WriteText(`{"type":"Finalize"}`)
}

// Results delivers partial and final transcripts; it is closed when the
// stream ends.
func (a *ASR) Results() <-chan provider.ASRResult { return a.results }

// Err reports why the stream ended (nil for a clean Close).
func (a *ASR) Err() error {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.err
}

// Close ends the stream politely and waits for the reader to stop.
func (a *ASR) Close() error {
	if a.closed.Swap(true) {
		<-a.done
		return nil
	}
	_ = a.conn.WriteText(`{"type":"CloseStream"}`)
	err := a.conn.Close()
	<-a.done
	return err
}

type resultsMsg struct {
	Type     string  `json:"type"`
	Start    float64 `json:"start"`
	Duration float64 `json:"duration"`
	IsFinal  bool    `json:"is_final"`
	Channel  struct {
		DetectedLanguage string `json:"detected_language"`
		Alternatives     []struct {
			Transcript string  `json:"transcript"`
			Confidence float64 `json:"confidence"`
		} `json:"alternatives"`
	} `json:"channel"`
}

func (a *ASR) readLoop() {
	defer close(a.done)
	defer close(a.results)
	for {
		op, data, err := a.conn.ReadMessage()
		if err != nil {
			var ce *ws.CloseError
			if !a.closed.Load() && !(errors.As(err, &ce) && ce.Code == ws.CloseNormal) {
				a.mu.Lock()
				a.err = err
				a.mu.Unlock()
			}
			return
		}
		if op != ws.OpText {
			continue
		}
		var m resultsMsg
		if json.Unmarshal(data, &m) != nil || m.Type != "Results" || len(m.Channel.Alternatives) == 0 {
			continue // Metadata, UtteranceEnd, SpeechStarted, ...
		}
		alt := m.Channel.Alternatives[0]
		if alt.Transcript == "" {
			continue
		}
		a.results <- provider.ASRResult{
			Text:         alt.Transcript,
			Final:        m.IsFinal,
			StartSamples: int64(m.Start * clock.SampleRate),
			EndSamples:   int64((m.Start + m.Duration) * clock.SampleRate),
			Confidence:   alt.Confidence,
			Language:     m.Channel.DetectedLanguage,
		}
	}
}
