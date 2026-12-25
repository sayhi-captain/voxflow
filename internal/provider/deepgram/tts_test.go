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
		defer func() { _ = c.Close() }()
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
	defer func() { _ = tts.Close() }()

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
		defer func() { _ = c.Close() }()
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
	defer func() { _ = tts.Close() }()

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

func TestTTSResolveModelByLanguage(t *testing.T) {
	tts, err := NewTTS(TTSConfig{APIKey: "dg-secret"})
	if err != nil {
		t.Fatalf("NewTTS: %v", err)
	}
	defer func() { _ = tts.Close() }()

	// English uses cheapest Aura-1 model on /v1/speak.
	model, endpoint := tts.ResolveModel("en-US")
	if model != DefaultTTSModel || endpoint != DefaultTTSURL {
		t.Fatalf("en-US: got (%q, %q), want (%q, %q)", model, endpoint, DefaultTTSModel, DefaultTTSURL)
	}

	// Chinese automatically routes to Flux TTS on /v2/speak.
	model, endpoint = tts.ResolveModel("zh-CN")
	if model != DefaultFluxZHModel || endpoint != DefaultFluxTTSURL {
		t.Fatalf("zh-CN: got (%q, %q), want (%q, %q)", model, endpoint, DefaultFluxZHModel, DefaultFluxTTSURL)
	}

	// Spanish routes to Aura-2 (cheaper than Flux).
	model, endpoint = tts.ResolveModel("es")
	if model != "aura-2-selena-es" || endpoint != DefaultTTSURL {
		t.Fatalf("es: got (%q, %q), want (aura-2-selena-es, %q)", model, endpoint, DefaultTTSURL)
	}

	if got := tts.ActiveCap(); got != "deepgram/"+DefaultTTSModel {
		t.Fatalf("initial ActiveCap = %q, want deepgram/%s", got, DefaultTTSModel)
	}
}

func TestTTSFluxV2NoEarlyFlushAndSpeechMetadataCompletion(t *testing.T) {
	var mu sync.Mutex
	var gotModel string
	var received []string

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		c, err := (&ws.Upgrader{}).Accept(w, r)
		if err != nil {
			return
		}
		defer func() { _ = c.Close() }()
		mu.Lock()
		gotModel = r.URL.Query().Get("model")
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
				binary.LittleEndian.PutUint16(buf[0:], 111)
				binary.LittleEndian.PutUint16(buf[2:], 222)
				_ = c.WriteBinary(buf)
			case "Flush":
				// Flux v2 emits SpeechMetadata as terminal signal when Flush is sent.
				_ = c.WriteText(`{"type":"SpeechMetadata"}`)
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
	defer func() { _ = tts.Close() }()

	got := make(chan provider.TTSAudio, 8)
	in, err := tts.Open(context.Background(), provider.TTSRequest{Language: "zh-CN"}, func(a provider.TTSAudio) {
		got <- a
	})
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	if capStr := tts.ActiveCap(); capStr != "deepgram/"+DefaultFluxZHModel {
		t.Fatalf("ActiveCap after zh Open = %q, want deepgram/%s", capStr, DefaultFluxZHModel)
	}

	// First chunk with last=false MUST NOT trigger an early Flush on Flux v2.
	if err := in.Push("你好，", false); err != nil {
		t.Fatalf("Push 1: %v", err)
	}
	if err := in.Push("我是语音助手。", true); err != nil {
		t.Fatalf("Push 2: %v", err)
	}

	var sawFinal bool
	var samples []int16
	deadline := time.After(2 * time.Second)
	for !sawFinal {
		select {
		case a := <-got:
			if a.Err != nil {
				t.Fatalf("unexpected err: %v", a.Err)
			}
			samples = append(samples, a.PCM...)
			if a.Final {
				sawFinal = true
			}
		case <-deadline:
			t.Fatal("timed out waiting for Flux v2 SpeechMetadata completion")
		}
	}
	if len(samples) != 4 {
		t.Fatalf("samples len = %d, want 4", len(samples))
	}

	mu.Lock()
	defer mu.Unlock()
	if gotModel != DefaultFluxZHModel {
		t.Fatalf("gotModel = %q, want %q", gotModel, DefaultFluxZHModel)
	}
	// Expect exactly: Speak, Speak, Flush (no mid-turn early Flush), and no spurious spaces after CJK punctuation.
	if len(received) < 3 ||
		!strings.Contains(received[0], `"text":"你好，"`) ||
		!strings.Contains(received[1], `"text":"我是语音助手。"`) ||
		!strings.Contains(received[2], `"Flush"`) {
		t.Fatalf("received = %v, want [Speak(你好，), Speak(我是语音助手。), Flush]", received)
	}
}

func TestTTSSpeakAppendsSpaceBetweenEnglishChunks(t *testing.T) {
	var mu sync.Mutex
	var spoken []string

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		c, err := (&ws.Upgrader{}).Accept(w, r)
		if err != nil {
			return
		}
		defer func() { _ = c.Close() }()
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
				Text string `json:"text"`
			}
			_ = json.Unmarshal(data, &m)
			switch m.Type {
			case "Speak":
				mu.Lock()
				spoken = append(spoken, m.Text)
				mu.Unlock()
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
	defer func() { _ = tts.Close() }()

	done := make(chan struct{})
	in, err := tts.Open(context.Background(), provider.TTSRequest{Language: "en-US"}, func(a provider.TTSAudio) {
		if a.Final {
			close(done)
		}
	})
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	if err := in.Push("Hello world.", false); err != nil {
		t.Fatalf("Push 1: %v", err)
	}
	if err := in.Push("How are you?", true); err != nil {
		t.Fatalf("Push 2: %v", err)
	}
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for Final")
	}

	mu.Lock()
	defer mu.Unlock()
	if len(spoken) != 2 || spoken[0] != "Hello world. " || spoken[1] != "How are you?" {
		t.Fatalf("spoken = %q, want [\"Hello world. \" \"How are you?\"]", spoken)
	}
}

func TestTTSAuraEarlyFlushDoesNotTruncateSubsequentChunks(t *testing.T) {
	// Reproduces the live multi-chunk Aura (/v1/speak) race: chunk 0 triggers an
	// early Flush, then chunks 1..2 and final Flush arrive BEFORE the server
	// finishes synthesizing chunk 0 and sends the first Flushed ack. The client
	// must wait for ALL Flushed acks instead of closing after chunk 0.
	flushCount := 0
	var serverBuf []int16

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		c, err := (&ws.Upgrader{}).Accept(w, r)
		if err != nil {
			return
		}
		defer func() { _ = c.Close() }()

		// Buffer incoming frames briefly so both early Flush and final Flush are
		// sent by the client before the first Flushed ack is emitted.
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
				Text string `json:"text"`
			}
			_ = json.Unmarshal(data, &m)
			switch m.Type {
			case "Speak":
				switch {
				case strings.HasPrefix(m.Text, "Hi there"):
					serverBuf = append(serverBuf, 1001)
				case strings.HasPrefix(m.Text, "I'm Vox"):
					serverBuf = append(serverBuf, 2002)
				case strings.HasPrefix(m.Text, "How can I help"):
					serverBuf = append(serverBuf, 3003)
				}
			case "Flush":
				flushCount++
				if flushCount == 1 {
					// Delay early-flush synthesis slightly so client sends chunks 1..2 + final Flush first.
					time.Sleep(40 * time.Millisecond)
				}
				buf := make([]byte, len(serverBuf)*2)
				for i, s := range serverBuf {
					binary.LittleEndian.PutUint16(buf[2*i:], uint16(s))
				}
				serverBuf = serverBuf[:0]
				if len(buf) > 0 {
					_ = c.WriteBinary(buf)
				}
				_ = c.WriteText(`{"type":"Flushed","sequence_id":` + string(rune('0'+flushCount)) + `}`)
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
	defer func() { _ = tts.Close() }()

	got := make(chan provider.TTSAudio, 16)
	in, err := tts.Open(context.Background(), provider.TTSRequest{Language: "en-US"}, func(a provider.TTSAudio) {
		got <- a
	})
	if err != nil {
		t.Fatalf("Open: %v", err)
	}

	if err := in.Push("Hi there, nice to meet you too!", false); err != nil {
		t.Fatalf("Push 0: %v", err)
	}
	if err := in.Push("I'm Vox, your voice assistant.", false); err != nil {
		t.Fatalf("Push 1: %v", err)
	}
	if err := in.Push("How can I help you today?", false); err != nil {
		t.Fatalf("Push 2: %v", err)
	}
	if err := in.Push("", true); err != nil {
		t.Fatalf("Push final: %v", err)
	}

	var samples []int16
	var sawFinal bool
	deadline := time.After(2 * time.Second)
	for !sawFinal {
		select {
		case a := <-got:
			if a.Err != nil {
				t.Fatalf("unexpected err: %v", a.Err)
			}
			samples = append(samples, a.PCM...)
			if a.Final {
				sawFinal = true
			}
		case <-deadline:
			t.Fatal("timed out waiting for all Aura chunks and Final")
		}
	}

	if len(samples) != 3 || samples[0] != 1001 || samples[1] != 2002 || samples[2] != 3003 {
		t.Fatalf("samples = %v, want [1001 2002 3003] (all chunks must be delivered)", samples)
	}
}

func TestTTSWarmLanguagesPrewarmsDistinctPools(t *testing.T) {
	var mu sync.Mutex
	warmedModels := make(map[string]int)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		c, err := (&ws.Upgrader{}).Accept(w, r)
		if err != nil {
			return
		}
		defer func() { _ = c.Close() }()
		m := r.URL.Query().Get("model")
		mu.Lock()
		warmedModels[m]++
		mu.Unlock()
		for {
			if _, _, err := c.ReadMessage(); err != nil {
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
	defer func() { _ = tts.Close() }()

	if err := tts.WarmLanguages(context.Background(), []string{"multi", "zh", "en", "zh-CN"}); err != nil {
		t.Fatalf("WarmLanguages: %v", err)
	}

	mu.Lock()
	defer mu.Unlock()
	if warmedModels[DefaultTTSModel] < 1 {
		t.Fatalf("expected default EN model %q to be pre-warmed, got %v", DefaultTTSModel, warmedModels)
	}
	if warmedModels[DefaultFluxZHModel] < 1 {
		t.Fatalf("expected ZH model %q to be pre-warmed, got %v", DefaultFluxZHModel, warmedModels)
	}
	if len(warmedModels) != 2 {
		t.Fatalf("expected exactly 2 deduplicated model pools, got %v", warmedModels)
	}
}

func TestTTSFluxV2IgnoresFlushedBeforeAudioAndCompletesOnSpeechMetadata(t *testing.T) {
	// Reproduces the live /v2/speak (Flux TTS) turn sequence where the server
	// emits Flushed upon receiving Flush BEFORE audio frames finish streaming,
	// followed by binary PCM frames and finally SpeechMetadata.
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		c, err := (&ws.Upgrader{}).Accept(w, r)
		if err != nil {
			return
		}
		defer func() { _ = c.Close() }()

		_ = c.WriteText(`{"type":"Connected","request_id":"req-1"}`)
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
			case "Flush":
				_ = c.WriteText(`{"type":"SpeechStarted","speech_id":"dg_sp_0123456789ab"}`)
				_ = c.WriteText(`{"type":"Flushed","speech_id":"dg_sp_0123456789ab"}`)
				buf := make([]byte, 4)
				binary.LittleEndian.PutUint16(buf[0:], 321)
				binary.LittleEndian.PutUint16(buf[2:], 654)
				_ = c.WriteBinary(buf)
				_ = c.WriteText(`{"type":"SpeechMetadata","speech_id":"dg_sp_0123456789ab"}`)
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
	defer func() { _ = tts.Close() }()

	got := make(chan provider.TTSAudio, 8)
	in, err := tts.Open(context.Background(), provider.TTSRequest{Language: "zh"}, func(a provider.TTSAudio) {
		got <- a
	})
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	if err := in.Push("哈喽，", false); err != nil {
		t.Fatalf("Push 1: %v", err)
	}
	if err := in.Push("有什么可以帮你的？", true); err != nil {
		t.Fatalf("Push 2: %v", err)
	}

	var samples []int16
	var sawFinal bool
	deadline := time.After(2 * time.Second)
	for !sawFinal {
		select {
		case a := <-got:
			if a.Err != nil {
				t.Fatalf("unexpected err: %v", a.Err)
			}
			samples = append(samples, a.PCM...)
			if a.Final {
				sawFinal = true
			}
		case <-deadline:
			t.Fatal("timed out waiting for Flux v2 SpeechMetadata")
		}
	}
	if len(samples) != 2 || samples[0] != 321 || samples[1] != 654 {
		t.Fatalf("samples = %v, want [321 654] (Flushed must not terminate Flux v2 stream before audio)", samples)
	}
}

func TestDeepgramTTSFirstAudioTimeoutRetriesFreshConn(t *testing.T) {
	var mu sync.Mutex
	var connNum int
	var up ws.Upgrader
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		c, err := up.Accept(w, r)
		if err != nil {
			return
		}
		defer func() { _ = c.Close() }()
		mu.Lock()
		connNum++
		id := connNum
		mu.Unlock()

		for {
			op, data, err := c.ReadMessage()
			if err != nil {
				return
			}
			if op != ws.OpText {
				continue
			}
			// Connection #1 stalls silently without closing or sending audio.
			if id == 1 {
				continue
			}
			var m struct {
				Type string `json:"type"`
			}
			_ = json.Unmarshal(data, &m)
			switch m.Type {
			case "Speak":
				buf := make([]byte, 4)
				binary.LittleEndian.PutUint16(buf[0:], 77)
				binary.LittleEndian.PutUint16(buf[2:], 88)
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
		APIKey:            "dg-secret",
		URL:               "ws" + strings.TrimPrefix(srv.URL, "http"),
		FirstAudioTimeout: 80 * time.Millisecond,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = tts.Close() }()

	got := make(chan provider.TTSAudio, 8)
	in, err := tts.Open(context.Background(), provider.TTSRequest{Language: "en-US"}, func(a provider.TTSAudio) {
		got <- a
	})
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	if err := in.Push("Wake up stalled socket.", true); err != nil {
		t.Fatalf("Push: %v", err)
	}

	var samples []int16
	var sawFinal bool
	deadline := time.After(2 * time.Second)
	for !sawFinal {
		select {
		case a := <-got:
			if a.Err != nil {
				t.Fatalf("expected transparent retry after first-audio timeout, got err: %v", a.Err)
			}
			samples = append(samples, a.PCM...)
			if a.Final {
				sawFinal = true
			}
		case <-deadline:
			t.Fatal("timed out waiting for retried TTS audio")
		}
	}
	if len(samples) != 2 || samples[0] != 77 || samples[1] != 88 {
		t.Fatalf("samples = %v, want [77 88]", samples)
	}
}

func TestDeepgramTTSFirstAudioTimeoutSurfacesErrAfterRetry(t *testing.T) {
	var up ws.Upgrader
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		c, err := up.Accept(w, r)
		if err != nil {
			return
		}
		defer func() { _ = c.Close() }()
		for {
			if _, _, err := c.ReadMessage(); err != nil {
				return
			}
		}
	}))
	defer srv.Close()

	tts, err := NewTTS(TTSConfig{
		APIKey:            "dg-secret",
		URL:               "ws" + strings.TrimPrefix(srv.URL, "http"),
		FirstAudioTimeout: 50 * time.Millisecond,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = tts.Close() }()

	got := make(chan provider.TTSAudio, 8)
	in, err := tts.Open(context.Background(), provider.TTSRequest{Language: "en-US"}, func(a provider.TTSAudio) {
		got <- a
	})
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	if err := in.Push("Always stalled.", true); err != nil {
		t.Fatalf("Push: %v", err)
	}

	select {
	case a := <-got:
		if !a.Final || a.Err == nil || !strings.Contains(a.Err.Error(), "first audio timeout") {
			t.Fatalf("got = %+v, want Final with first audio timeout error", a)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for first-audio timeout error")
	}
}
