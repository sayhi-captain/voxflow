package cartesia

import (
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/sayhi-captain/voxflow/internal/provider"
	"github.com/sayhi-captain/voxflow/internal/ws"
)

type fakeSrv struct {
	conns   atomic.Int32
	mu      sync.Mutex
	reqs    []map[string]any
	apiKey  string
	version string
	query   string
	// errorOn: transcript text that triggers an error message.
	errorOn string
	// rawChunks, if set, replaces the default audio chunk for each text push.
	rawChunks [][]byte
}

func pcmB64(vals ...int16) string {
	b := make([]byte, 2*len(vals))
	for i, v := range vals {
		binary.LittleEndian.PutUint16(b[2*i:], uint16(v))
	}
	return base64.StdEncoding.EncodeToString(b)
}

func (f *fakeSrv) handler(w http.ResponseWriter, r *http.Request) {
	c, err := (&ws.Upgrader{}).Accept(w, r)
	if err != nil {
		return
	}
	defer func() { _ = c.Close() }()
	f.conns.Add(1)
	f.mu.Lock()
	f.apiKey, f.version, f.query = r.Header.Get("X-API-Key"), r.Header.Get("Cartesia-Version"), r.URL.RawQuery
	f.mu.Unlock()
	for {
		_, data, err := c.ReadMessage()
		if err != nil {
			return
		}
		var m map[string]any
		_ = json.Unmarshal(data, &m)
		f.mu.Lock()
		f.reqs = append(f.reqs, m)
		f.mu.Unlock()
		id, _ := m["context_id"].(string)
		if m["cancel"] == true {
			continue
		}
		text, _ := m["transcript"].(string)
		if f.errorOn != "" && strings.Contains(text, f.errorOn) {
			_ = c.WriteText(`{"type":"error","context_id":"` + id + `","status_code":400,"title":"Bad","message":"nope"}`)
			continue
		}
		if text != "" && f.rawChunks != nil {
			for _, rc := range f.rawChunks {
				_ = c.WriteText(`{"type":"chunk","context_id":"` + id + `","data":"` + base64.StdEncoding.EncodeToString(rc) + `","done":false,"status_code":206}`)
			}
		} else if text != "" {
			_ = c.WriteText(`{"type":"chunk","context_id":"` + id + `","data":"` + pcmB64(1, 2, 3, -4) + `","done":false,"status_code":206}`)
		}
		if m["continue"] == false {
			_ = c.WriteText(`{"type":"done","context_id":"` + id + `","done":true,"status_code":200}`)
		}
	}
}

func newTTS(t *testing.T, f *fakeSrv) (*TTS, func()) {
	srv := httptest.NewServer(http.HandlerFunc(f.handler))
	tts, err := New(Config{APIKey: "ck", VoiceID: "voice-1", URL: "ws" + strings.TrimPrefix(srv.URL, "http")})
	if err != nil {
		t.Fatal(err)
	}
	return tts, func() { _ = tts.Close(); srv.Close() }
}

func TestStreamingContextAndAudio(t *testing.T) {
	f := &fakeSrv{}
	tts, done := newTTS(t, f)
	defer done()

	got := make(chan provider.TTSAudio, 16)
	in, err := tts.Open(context.Background(), provider.TTSRequest{}, func(a provider.TTSAudio) { got <- a })
	if err != nil {
		t.Fatal(err)
	}
	if err := in.Push("Hello there.", false); err != nil {
		t.Fatal(err)
	}
	if err := in.Push("How are you?", false); err != nil {
		t.Fatal(err)
	}
	if err := in.Push("", true); err != nil {
		t.Fatal(err)
	}

	recv := func() provider.TTSAudio {
		select {
		case a := <-got:
			return a
		case <-time.After(2 * time.Second):
			t.Fatal("timed out")
			return provider.TTSAudio{}
		}
	}
	a1 := recv()
	if !a1.First || len(a1.PCM) != 4 || a1.PCM[3] != -4 {
		t.Fatalf("first chunk = %+v", a1)
	}
	if a2 := recv(); a2.First || len(a2.PCM) != 4 {
		t.Fatalf("second chunk = %+v", a2)
	}
	if fin := recv(); !fin.Final || fin.Err != nil {
		t.Fatalf("final = %+v", fin)
	}

	f.mu.Lock()
	defer f.mu.Unlock()
	if f.apiKey != "ck" || f.version != DefaultVersion || !strings.Contains(f.query, "cartesia_version="+DefaultVersion) {
		t.Fatalf("auth/version: key=%q ver=%q query=%q", f.apiKey, f.version, f.query)
	}
	if len(f.reqs) != 3 {
		t.Fatalf("requests = %d", len(f.reqs))
	}
	id := f.reqs[0]["context_id"]
	for i, r := range f.reqs {
		if r["context_id"] != id {
			t.Fatalf("req %d changed context", i)
		}
		of := r["output_format"].(map[string]any)
		if r["model_id"] != DefaultModel || r["voice"] != "voice-1" ||
			of["container"] != "raw" || of["encoding"] != "pcm_s16le" || of["sample_rate"] != float64(16000) {
			t.Fatalf("req %d fields: %v", i, r)
		}
	}
	// continue flags and the trailing-space rule.
	if f.reqs[0]["continue"] != true || f.reqs[0]["transcript"] != "Hello there. " ||
		f.reqs[1]["transcript"] != "How are you? " || f.reqs[2]["continue"] != false || f.reqs[2]["transcript"] != "" {
		t.Fatalf("continuation fields wrong: %v", f.reqs)
	}
}

func TestConnectionReusedAcrossContexts(t *testing.T) {
	f := &fakeSrv{}
	tts, done := newTTS(t, f)
	defer done()
	for i := 0; i < 3; i++ {
		fin := make(chan provider.TTSAudio, 8)
		in, err := tts.Open(context.Background(), provider.TTSRequest{}, func(a provider.TTSAudio) {
			if a.Final {
				fin <- a
			}
		})
		if err != nil {
			t.Fatal(err)
		}
		_ = in.Push("hi", true)
		select {
		case <-fin:
		case <-time.After(2 * time.Second):
			t.Fatalf("context %d never finished", i)
		}
	}
	if n := f.conns.Load(); n != 1 {
		t.Fatalf("connections = %d, want 1 (no idle pools, one persistent socket)", n)
	}
}

func TestCancelSendsCancelAndSilencesSink(t *testing.T) {
	f := &fakeSrv{}
	tts, done := newTTS(t, f)
	defer done()
	ctx, cancel := context.WithCancel(context.Background())
	var calls atomic.Int32
	in, err := tts.Open(ctx, provider.TTSRequest{}, func(provider.TTSAudio) { calls.Add(1) })
	if err != nil {
		t.Fatal(err)
	}
	cancel()
	deadline := time.Now().Add(2 * time.Second)
	var sawCancel bool
	for time.Now().Before(deadline) && !sawCancel {
		f.mu.Lock()
		for _, r := range f.reqs {
			if r["cancel"] == true {
				sawCancel = true
			}
		}
		f.mu.Unlock()
		time.Sleep(10 * time.Millisecond)
	}
	if !sawCancel {
		t.Fatal("no cancel message sent to Cartesia")
	}
	if err := in.Push("late text", false); err == nil {
		t.Fatal("Push after cancel should fail")
	}
	time.Sleep(50 * time.Millisecond)
	if calls.Load() != 0 {
		t.Fatalf("sink called %d times after cancel", calls.Load())
	}
}

func TestServerErrorEndsContext(t *testing.T) {
	f := &fakeSrv{errorOn: "boom"}
	tts, done := newTTS(t, f)
	defer done()
	got := make(chan provider.TTSAudio, 4)
	in, _ := tts.Open(context.Background(), provider.TTSRequest{}, func(a provider.TTSAudio) { got <- a })
	_ = in.Push("boom", false)
	select {
	case a := <-got:
		if !a.Final || a.Err == nil || !strings.Contains(a.Err.Error(), "nope") {
			t.Fatalf("got %+v", a)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("no error delivered")
	}
}

func TestConnectionLossFailsContextsAndRedials(t *testing.T) {
	var drop atomic.Bool
	var conns atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		c, err := (&ws.Upgrader{}).Accept(w, r)
		if err != nil {
			return
		}
		conns.Add(1)
		if drop.Load() {
			_, _, _ = c.ReadMessage()
			_ = c.CloseWith(ws.CloseInternalFail, "bye")
			return
		}
		for {
			_, data, err := c.ReadMessage()
			if err != nil {
				return
			}
			var m map[string]any
			_ = json.Unmarshal(data, &m)
			id, _ := m["context_id"].(string)
			_ = c.WriteText(`{"type":"done","context_id":"` + id + `","done":true}`)
		}
	}))
	defer srv.Close()
	tts, _ := New(Config{APIKey: "k", VoiceID: "v", URL: "ws" + strings.TrimPrefix(srv.URL, "http")})
	defer func() { _ = tts.Close() }()

	drop.Store(true)
	got := make(chan provider.TTSAudio, 4)
	in, _ := tts.Open(context.Background(), provider.TTSRequest{}, func(a provider.TTSAudio) { got <- a })
	_ = in.Push("x", false)
	select {
	case a := <-got:
		if !a.Final || a.Err == nil || !strings.Contains(a.Err.Error(), "connection lost") {
			t.Fatalf("got %+v", a)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("lost connection not reported")
	}

	drop.Store(false)
	got2 := make(chan provider.TTSAudio, 4)
	in2, err := tts.Open(context.Background(), provider.TTSRequest{}, func(a provider.TTSAudio) { got2 <- a })
	if err != nil {
		t.Fatalf("redial failed: %v", err)
	}
	_ = in2.Push("y", true)
	select {
	case a := <-got2:
		if !a.Final || a.Err != nil {
			t.Fatalf("after redial: %+v", a)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("no response after redial")
	}
	if conns.Load() != 2 {
		t.Fatalf("connections = %d, want 2", conns.Load())
	}
}

func TestNewValidates(t *testing.T) {
	if _, err := New(Config{VoiceID: "v"}); err == nil {
		t.Fatal("missing key accepted")
	}
	if _, err := New(Config{APIKey: "k"}); err == nil || !strings.Contains(err.Error(), "CARTESIA_VOICE_ID") {
		t.Fatalf("err = %v", err)
	}
}

func TestWarmDialsOnceAndOpenReusesIt(t *testing.T) {
	f := &fakeSrv{}
	tts, cleanup := newTTS(t, f)
	defer cleanup()
	ctx := context.Background()
	if err := tts.Warm(ctx); err != nil {
		t.Fatal(err)
	}
	if err := tts.Warm(ctx); err != nil {
		t.Fatal(err)
	}
	deadline := time.Now().Add(time.Second)
	for f.conns.Load() == 0 && time.Now().Before(deadline) {
		time.Sleep(5 * time.Millisecond)
	}
	if got := f.conns.Load(); got != 1 {
		t.Fatalf("connections after two Warm calls = %d, want 1", got)
	}
	in, err := tts.Open(ctx, provider.TTSRequest{}, func(provider.TTSAudio) {})
	if err != nil {
		t.Fatal(err)
	}
	_ = in.Push("hello there", true)
	time.Sleep(50 * time.Millisecond)
	if got := f.conns.Load(); got != 1 {
		t.Fatalf("Open dialed again after Warm: %d connections", got)
	}
}

func TestChunkBoundaryInsideASampleDoesNotShiftAudio(t *testing.T) {
	// Samples 1..6 as little-endian bytes, split 5 / 3 / 4 bytes: both
	// boundaries fall inside a sample.
	var all []byte
	for v := int16(1); v <= 6; v++ {
		all = append(all, byte(v), byte(v>>8))
	}
	f := &fakeSrv{rawChunks: [][]byte{all[:5], all[5:8], all[8:]}}
	tts, cleanup := newTTS(t, f)
	defer cleanup()
	var mu sync.Mutex
	var got []int16
	done := make(chan struct{})
	in, err := tts.Open(context.Background(), provider.TTSRequest{}, func(a provider.TTSAudio) {
		mu.Lock()
		got = append(got, a.PCM...)
		mu.Unlock()
		if a.Final {
			close(done)
		}
	})
	if err != nil {
		t.Fatal(err)
	}
	_ = in.Push("hello", true)
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("no final")
	}
	mu.Lock()
	defer mu.Unlock()
	want := []int16{1, 2, 3, 4, 5, 6}
	if len(got) != len(want) {
		t.Fatalf("got %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("got %v, want %v", got, want)
		}
	}
}

func TestMaxBufferDelayMsWireEncoding(t *testing.T) {
	// nil must omit max_buffer_delay_ms from wire JSON.
	f1 := &fakeSrv{}
	tts1, done1 := newTTS(t, f1)
	defer done1()
	fin1 := make(chan struct{})
	in1, err := tts1.Open(context.Background(), provider.TTSRequest{}, func(a provider.TTSAudio) {
		if a.Final {
			close(fin1)
		}
	})
	if err != nil {
		t.Fatal(err)
	}
	_ = in1.Push("hi", true)
	select {
	case <-fin1:
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for default config")
	}
	f1.mu.Lock()
	if _, exists := f1.reqs[0]["max_buffer_delay_ms"]; exists {
		f1.mu.Unlock()
		t.Fatalf("max_buffer_delay_ms should be omitted when nil, got %v", f1.reqs[0])
	}
	f1.mu.Unlock()

	// Explicit 0 must be encoded as max_buffer_delay_ms: 0 (disables server buffering).
	zero := 0
	f0 := &fakeSrv{}
	srv0 := httptest.NewServer(http.HandlerFunc(f0.handler))
	defer srv0.Close()
	tts0, err := New(Config{
		APIKey:           "ck",
		VoiceID:          "voice-1",
		URL:              "ws" + strings.TrimPrefix(srv0.URL, "http"),
		MaxBufferDelayMs: &zero,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = tts0.Close() }()
	fin0 := make(chan struct{})
	in0, err := tts0.Open(context.Background(), provider.TTSRequest{}, func(a provider.TTSAudio) {
		if a.Final {
			close(fin0)
		}
	})
	if err != nil {
		t.Fatal(err)
	}
	_ = in0.Push("hello", true)
	select {
	case <-fin0:
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for explicit 0 max_buffer_delay_ms")
	}
	f0.mu.Lock()
	val0, exists0 := f0.reqs[0]["max_buffer_delay_ms"]
	f0.mu.Unlock()
	if !exists0 || val0 != float64(0) {
		t.Fatalf("explicit 0 max_buffer_delay_ms = (%v, %v), want (0, true)", val0, exists0)
	}

	// Positive value must be encoded as max_buffer_delay_ms.
	delay := 150
	f2 := &fakeSrv{}
	srv := httptest.NewServer(http.HandlerFunc(f2.handler))
	defer srv.Close()
	tts2, err := New(Config{
		APIKey:           "ck",
		VoiceID:          "voice-1",
		URL:              "ws" + strings.TrimPrefix(srv.URL, "http"),
		MaxBufferDelayMs: &delay,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = tts2.Close() }()
	fin2 := make(chan struct{})
	in2, err := tts2.Open(context.Background(), provider.TTSRequest{}, func(a provider.TTSAudio) {
		if a.Final {
			close(fin2)
		}
	})
	if err != nil {
		t.Fatal(err)
	}
	_ = in2.Push("hello", true)
	select {
	case <-fin2:
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for max_buffer_delay_ms config")
	}
	f2.mu.Lock()
	defer f2.mu.Unlock()
	if got := f2.reqs[0]["max_buffer_delay_ms"]; got != float64(150) {
		t.Fatalf("max_buffer_delay_ms = %v, want 150", got)
	}
}

func TestLanguageWireEncoding(t *testing.T) {
	f := &fakeSrv{}
	srv := httptest.NewServer(http.HandlerFunc(f.handler))
	defer srv.Close()
	tts, err := New(Config{
		APIKey:  "ck",
		VoiceID: "voice-1",
		URL:     "ws" + strings.TrimPrefix(srv.URL, "http"),
	})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = tts.Close() }()

	// zh-CN should be encoded as ISO 639-1 "zh".
	fin1 := make(chan struct{})
	in1, err := tts.Open(context.Background(), provider.TTSRequest{Language: "zh-CN"}, func(a provider.TTSAudio) {
		if a.Final {
			close(fin1)
		}
	})
	if err != nil {
		t.Fatal(err)
	}
	_ = in1.Push("你好", true)
	select {
	case <-fin1:
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for zh-CN request")
	}

	// "multi" must omit the language field.
	fin2 := make(chan struct{})
	in2, err := tts.Open(context.Background(), provider.TTSRequest{Language: "multi"}, func(a provider.TTSAudio) {
		if a.Final {
			close(fin2)
		}
	})
	if err != nil {
		t.Fatal(err)
	}
	_ = in2.Push("hello", true)
	select {
	case <-fin2:
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for multi request")
	}

	f.mu.Lock()
	defer f.mu.Unlock()
	if len(f.reqs) < 2 {
		t.Fatalf("expected 2 requests, got %d", len(f.reqs))
	}
	if got := f.reqs[0]["language"]; got != "zh" {
		t.Fatalf("zh-CN language = %v, want %q", got, "zh")
	}
	if _, exists := f.reqs[1]["language"]; exists {
		t.Fatalf("multi should omit language field, got %v", f.reqs[1]["language"])
	}
}
