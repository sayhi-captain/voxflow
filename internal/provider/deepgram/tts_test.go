package deepgram

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/sayhi-captain/voxflow/internal/provider"
	"github.com/sayhi-captain/voxflow/internal/ws"
)

func TestNewTTSDefaultsToAura1AndValidatesKey(t *testing.T) {
	if _, err := NewTTS(TTSConfig{}); err == nil {
		t.Fatal("expected missing APIKey error")
	}
	tts, err := NewTTS(TTSConfig{APIKey: "dg-key"})
	if err != nil {
		t.Fatalf("NewTTS: %v", err)
	}
	if tts.cfg.Model != DefaultTTSModel {
		t.Fatalf("Model = %q, want %q", tts.cfg.Model, DefaultTTSModel)
	}
	u := tts.dialURL()
	if !strings.Contains(u, "model=aura-asteria-en") ||
		!strings.Contains(u, "encoding=linear16") ||
		!strings.Contains(u, "sample_rate=16000") {
		t.Fatalf("unexpected dialURL: %s", u)
	}

	// Voice overrides default model when Model is empty or still default.
	tts2, err := NewTTS(TTSConfig{APIKey: "dg-key", Model: DefaultTTSModel, Voice: "aura-luna-en"})
	if err != nil {
		t.Fatalf("NewTTS voice override: %v", err)
	}
	if tts2.cfg.Model != "aura-luna-en" {
		t.Fatalf("Model = %q, want aura-luna-en", tts2.cfg.Model)
	}
}

func TestDecodeLinear16CarriesOddByteAcrossFrames(t *testing.T) {
	// Two samples: 0x0102 (258) and 0x0304 (772), split after 3 bytes.
	full := make([]byte, 4)
	binary.LittleEndian.PutUint16(full[0:], 258)
	binary.LittleEndian.PutUint16(full[2:], 772)

	pcm1, carry := decodeLinear16(nil, full[:3])
	if len(pcm1) != 1 || pcm1[0] != 258 || len(carry) != 1 {
		t.Fatalf("chunk1: pcm=%v carry=%v", pcm1, carry)
	}
	pcm2, carry2 := decodeLinear16(carry, full[3:])
	if len(pcm2) != 1 || pcm2[0] != 772 || len(carry2) != 0 {
		t.Fatalf("chunk2: pcm=%v carry=%v", pcm2, carry2)
	}
}

func TestTTSStreamSpeakFlushAndAudio(t *testing.T) {
	var mu sync.Mutex
	var gotAuth, gotModel, gotEncoding, gotRate string
	var received []string

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		c, err := (&ws.Upgrader{}).Accept(w, r)
		if err != nil {
			return
		}
		defer c.Close()
		mu.Lock()
		gotAuth = r.Header.Get("Authorization")
		gotModel = r.URL.Query().Get("model")
		gotEncoding = r.URL.Query().Get("encoding")
		gotRate = r.URL.Query().Get("sample_rate")
		mu.Unlock()

		for {
			op, data, err := c.ReadMessage()
			if err != nil {
				return
			}
			if op != ws.OpText {
				continue
			}
			mu.Lock()
			received = append(received, string(data))
			mu.Unlock()
			var m struct {
				Type string `json:"type"`
			}
			_ = json.Unmarshal(data, &m)
			switch m.Type {
			case "Speak":
				buf := make([]byte, 4)
				binary.LittleEndian.PutUint16(buf[0:], 1234)
				binary.LittleEndian.PutUint16(buf[2:], 5678)
				_ = c.WriteBinary(buf)
			case "Flush":
				_ = c.WriteText(`{"type":"Flushed","sequence_id":1}`)
			case "Close":
				return
			}
		}
	}))
	defer srv.Close()

	tts, err := NewTTS(TTSConfig{
		APIKey: "dg-secret",
		URL:    "ws" + strings.TrimPrefix(srv.URL, "http"),
	})
	if err != nil {
		t.Fatal(err)
	}
	defer tts.Close()

	got := make(chan provider.TTSAudio, 8)
	in, err := tts.Open(context.Background(), provider.TTSRequest{}, func(a provider.TTSAudio) {
		got <- a
	})
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	if err := in.Push("Hello from Aura.", true); err != nil {
		t.Fatalf("Push: %v", err)
	}

	var samples []int16
	var sawFirst, sawFinal bool
	deadline := time.After(2 * time.Second)
	for !sawFinal {
		select {
		case a := <-got:
			if a.Err != nil {
				t.Fatalf("unexpected TTSAudio err: %v", a.Err)
			}
			if a.First {
				sawFirst = true
			}
			samples = append(samples, a.PCM...)
			if a.Final {
				sawFinal = true
			}
		case <-deadline:
			t.Fatal("timed out waiting for TTS audio and Final")
		}
	}
	if !sawFirst || len(samples) != 2 || samples[0] != 1234 || samples[1] != 5678 {
		t.Fatalf("sawFirst=%v samples=%v", sawFirst, samples)
	}

	mu.Lock()
	defer mu.Unlock()
	if gotAuth != "Token dg-secret" || gotModel != DefaultTTSModel || gotEncoding != "linear16" || gotRate != "16000" {
		t.Fatalf("handshake auth=%q model=%q encoding=%q rate=%q", gotAuth, gotModel, gotEncoding, gotRate)
	}
	if len(received) < 2 || !strings.Contains(received[0], `"Speak"`) || !strings.Contains(received[1], `"Flush"`) {
		t.Fatalf("received messages = %v", received)
	}
}

func TestDeepgramTTSRetriesStalePooledConn(t *testing.T) {
	var connNum int
	var mu sync.Mutex
	var up ws.Upgrader
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		c, err := up.Accept(w, r)
		if err != nil {
			return
		}
		defer c.Close()
		mu.Lock()
		connNum++
		id := connNum
		mu.Unlock()

		// First connection simulates a stale pooled socket closed by upstream
		// with policy violation / unexpected EOF before returning any audio.
		if id == 1 {
			_ = c.Close()
			return
		}
		for {
			op, data, err := c.ReadMessage()
			if err != nil {
				return
			}
			if op != ws.OpText {
				continue
			}
			var m struct {
				Type string `json:"type"`
			}
			_ = json.Unmarshal(data, &m)
			switch m.Type {
			case "Speak":
				buf := make([]byte, 4)
				binary.LittleEndian.PutUint16(buf[0:], 42)
				binary.LittleEndian.PutUint16(buf[2:], 99)
				_ = c.WriteBinary(buf)
			case "Flush":
				_ = c.WriteText(`{"type":"Flushed","sequence_id":1}`)
			case "Close":
				return
			}
		}
	}))
	defer srv.Close()

	tts, err := NewTTS(TTSConfig{
		APIKey: "dg-secret",
		URL:    "ws" + strings.TrimPrefix(srv.URL, "http"),
	})
	if err != nil {
		t.Fatal(err)
	}
	defer tts.Close()

	// Warm puts conn #1 (which closes immediately) into the pool.
	if err := tts.Warm(context.Background()); err != nil {
		t.Fatalf("Warm: %v", err)
	}

	got := make(chan provider.TTSAudio, 8)
	in, err := tts.Open(context.Background(), provider.TTSRequest{}, func(a provider.TTSAudio) {
		got <- a
	})
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	if err := in.Push("Retry me smoothly.", true); err != nil {
		t.Fatalf("Push: %v", err)
	}

	var samples []int16
	var sawFinal bool
	deadline := time.After(2 * time.Second)
	for !sawFinal {
		select {
		case a := <-got:
			if a.Err != nil {
				t.Fatalf("expected transparent stale-conn retry, got err: %v", a.Err)
			}
			samples = append(samples, a.PCM...)
			if a.Final {
				sawFinal = true
			}
		case <-deadline:
			t.Fatal("timed out waiting for retried TTS audio")
		}
	}
	if len(samples) != 2 || samples[0] != 42 || samples[1] != 99 {
		t.Fatalf("samples = %v, want [42 99]", samples)
	}
}
