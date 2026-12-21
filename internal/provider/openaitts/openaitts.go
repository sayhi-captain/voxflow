// Package openaitts is a StreamingTTS for OpenAI-compatible /audio/speech
// endpoints (OpenAI, and most self-hosted gateways). Each pushed text chunk is
// synthesized by one streaming HTTP request; chunks within a context are spoken
// in order and the 24 kHz PCM response is resampled to the 16 kHz kernel rate.
package openaitts

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/sayhi-captain/voxflow/internal/audio"
	"github.com/sayhi-captain/voxflow/internal/provider"
)

const (
	DefaultURL   = "https://api.openai.com/v1/audio/speech"
	DefaultModel = "gpt-4o-mini-tts"
	DefaultVoice = "alloy"
	// nativeHz is the fixed sample rate of response_format=pcm.
	nativeHz = 24000
)

// Config selects model, voice and endpoint. Only APIKey is required.
type Config struct {
	APIKey string
	Model  string
	Voice  string
	URL    string
	Client *http.Client // default http.DefaultClient (honours HTTPS_PROXY)
}

// TTS synthesizes speech via an OpenAI-compatible speech endpoint.
type TTS struct{ cfg Config }

var _ provider.StreamingTTS = (*TTS)(nil)

// New validates cfg and applies defaults.
func New(cfg Config) (*TTS, error) {
	if strings.TrimSpace(cfg.APIKey) == "" {
		return nil, errors.New("openaitts: APIKey is required")
	}
	if cfg.Model == "" {
		cfg.Model = DefaultModel
	}
	if cfg.Voice == "" {
		cfg.Voice = DefaultVoice
	}
	if cfg.URL == "" {
		cfg.URL = DefaultURL
	}
	if cfg.Client == nil {
		cfg.Client = defaultHTTPClient()
	}
	return &TTS{cfg: cfg}, nil
}

func defaultHTTPClient() *http.Client {
	if base, ok := http.DefaultTransport.(*http.Transport); ok && base != nil {
		tr := base.Clone()
		tr.MaxIdleConns = 64
		tr.MaxIdleConnsPerHost = 32
		tr.IdleConnTimeout = 90 * time.Second
		return &http.Client{Transport: tr}
	}
	return http.DefaultClient
}

// Warm opens a keep-alive TLS connection to the speech endpoint host ahead of
// the first turn.
func (t *TTS) Warm(ctx context.Context) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodHead, t.cfg.URL, nil)
	if err != nil {
		return err
	}
	req.Header.Set("Authorization", "Bearer "+t.cfg.APIKey)
	resp, err := t.cfg.Client.Do(req)
	if err != nil {
		return fmt.Errorf("openaitts: warm: %w", err)
	}
	_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4<<10))
	_ = resp.Body.Close()
	if resp.StatusCode == http.StatusUnauthorized || resp.StatusCode == http.StatusPaymentRequired || resp.StatusCode == http.StatusForbidden {
		return fmt.Errorf("openaitts: warm: %s", resp.Status)
	}
	return nil
}

// Close is a no-op (HTTP connections are pooled by the client).
func (t *TTS) Close() error { return nil }

type job struct {
	text string
	last bool
}

type gen struct {
	t     *TTS
	ctx   context.Context
	sink  func(provider.TTSAudio)
	queue chan job
	first bool
	rs    *audio.Resampler
}

// Open starts a generation context; text arrives through the returned input.
func (t *TTS) Open(ctx context.Context, _ provider.TTSRequest, sink func(provider.TTSAudio)) (provider.TTSInput, error) {
	g := &gen{t: t, ctx: ctx, sink: sink, queue: make(chan job, 64), first: true,
		rs: audio.NewResampler(nativeHz, audio.SampleRate)}
	go g.run()
	return g, nil
}

// Push queues text; last=true ends the context once queued text is spoken.
func (g *gen) Push(text string, last bool) error {
	select {
	case g.queue <- job{text: strings.TrimSpace(text), last: last}:
		return nil
	case <-g.ctx.Done():
		return g.ctx.Err()
	}
}

func (g *gen) run() {
	for {
		select {
		case <-g.ctx.Done():
			return
		case j := <-g.queue:
			if j.text != "" {
				if err := g.speak(j.text); err != nil {
					if g.ctx.Err() == nil {
						g.sink(provider.TTSAudio{Final: true, Err: err})
					}
					return
				}
			}
			if j.last {
				if g.ctx.Err() == nil {
					g.sink(provider.TTSAudio{Final: true})
				}
				return
			}
		}
	}
}

func (g *gen) speak(text string) error {
	body, _ := json.Marshal(map[string]any{
		"model": g.t.cfg.Model, "voice": g.t.cfg.Voice, "input": text, "response_format": "pcm",
	})
	req, err := http.NewRequestWithContext(g.ctx, http.MethodPost, g.t.cfg.URL, bytes.NewReader(body))
	if err != nil {
		return err
	}
	req.Header.Set("Authorization", "Bearer "+g.t.cfg.APIKey)
	req.Header.Set("Content-Type", "application/json")
	resp, err := g.t.cfg.Client.Do(req)
	if err != nil {
		return fmt.Errorf("openaitts: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
		return fmt.Errorf("openaitts: %s: %s", resp.Status, strings.TrimSpace(string(b)))
	}
	buf := make([]byte, 4800) // 100 ms of 24 kHz PCM16
	var odd []byte            // a read can end mid-sample; carry the byte over
	for {
		n, rerr := resp.Body.Read(buf)
		if n > 0 {
			raw := append(odd, buf[:n]...)
			odd = nil
			if len(raw)%2 == 1 {
				odd = []byte{raw[len(raw)-1]}
				raw = raw[:len(raw)-1]
			}
			pcm := make([]int16, len(raw)/2)
			for i := range pcm {
				pcm[i] = int16(binary.LittleEndian.Uint16(raw[2*i:]))
			}
			if out := g.rs.Process(pcm); len(out) > 0 && g.ctx.Err() == nil {
				g.sink(provider.TTSAudio{First: g.first, PCM: out})
				g.first = false
			}
		}
		if rerr == io.EOF {
			return nil
		}
		if rerr != nil {
			return fmt.Errorf("openaitts: read: %w", rerr)
		}
	}
}
