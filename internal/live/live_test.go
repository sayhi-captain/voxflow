package live

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/sayhi-captain/voxflow/internal/clock"
	"github.com/sayhi-captain/voxflow/internal/experiment"
	"github.com/sayhi-captain/voxflow/internal/pacer"
	"github.com/sayhi-captain/voxflow/internal/provider"
	"github.com/sayhi-captain/voxflow/internal/ws"
)

// fakeASR emits one final transcript once it has heard ~400 ms of audio.
type fakeASR struct {
	mu      sync.Mutex
	bytes   int
	sent    bool
	res     chan provider.ASRResult
	closed  atomic.Bool
	pushErr error
}

func newFakeASR() *fakeASR { return &fakeASR{res: make(chan provider.ASRResult, 8)} }

func (f *fakeASR) Push(pcm []byte, pts int64) error {
	if f.pushErr != nil {
		return f.pushErr
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	f.bytes += len(pcm)
	if !f.sent && f.bytes >= 2*16000*4/10 {
		f.sent = true
		f.res <- provider.ASRResult{Text: "hello there", Final: true, StartSamples: 0, EndSamples: pts}
	}
	return nil
}
func (f *fakeASR) Finalize(context.Context) error     { return nil }
func (f *fakeASR) Results() <-chan provider.ASRResult { return f.res }
func (f *fakeASR) Close() error {
	if f.closed.CompareAndSwap(false, true) {
		close(f.res)
	}
	return nil
}

type echoLLM struct {
	reqs  atomic.Int32
	delay time.Duration
}

func (l *echoLLM) Generate(ctx context.Context, req provider.LLMRequest, sink func(provider.LLMChunk)) error {
	l.reqs.Add(1)
	go func() {
		time.Sleep(l.delay)
		sink(provider.LLMChunk{Text: "You said " + req.UserText + ". Nice to hear from you."})
		sink(provider.LLMChunk{Final: true})
	}()
	return nil
}

// toneTTS answers every Push with 100 ms of tone per call and ends on last.
type toneTTS struct{}
type toneIn struct {
	sink  func(provider.TTSAudio)
	first bool
}

func (toneTTS) Open(ctx context.Context, _ provider.TTSRequest, sink func(provider.TTSAudio)) (provider.TTSInput, error) {
	return &toneIn{sink: sink, first: true}, nil
}
func (t *toneIn) Push(text string, last bool) error {
	if text != "" {
		pcm := make([]int16, 1600)
		for i := range pcm {
			pcm[i] = int16(6000 * math.Sin(2*math.Pi*300*float64(i)/16000))
		}
		t.sink(provider.TTSAudio{First: t.first, PCM: pcm})
		t.first = false
	}
	if last {
		t.sink(provider.TTSAudio{Final: true})
	}
	return nil
}

type rig struct {
	srv  *httptest.Server
	live *Server
	llm  *echoLLM
	asr  *fakeASR
	url  string
}

func newRig(t *testing.T, mut func(*Config)) *rig {
	t.Helper()
	cfg := experiment.Default()
	cfg.Providers.MockRouteMs = 0
	cfg.Endpoint.FixedSilenceMs = 300
	r := &rig{llm: &echoLLM{}, asr: newFakeASR()}
	pc := clock.NewReal()
	pw := pacer.New()
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	go pw.Run(ctx, pc)
	lc := Config{
		Experiment: cfg, System: "test",
		NewASR: func(context.Context) (ASR, error) { return r.asr, nil },
		LLM:    r.llm, TTS: toneTTS{},
		Pacer: pw, PacerClock: pc,
		MaxCalls: 1, MaxCall: 20 * time.Second,
		CheckOrigin: func(*http.Request) bool { return true },
	}
	if mut != nil {
		mut(&lc)
	}
	s, err := New(lc)
	if err != nil {
		t.Fatal(err)
	}
	r.live = s
	mux := http.NewServeMux()
	mux.HandleFunc("/ws", s.ServeWS)
	r.srv = httptest.NewServer(mux)
	t.Cleanup(r.srv.Close)
	r.url = "ws" + strings.TrimPrefix(r.srv.URL, "http") + "/ws"
	return r
}

func tone(n int, amp float64) []byte {
	b := make([]byte, 2*n)
	for i := 0; i < n; i++ {
		v := int16(amp * math.Sin(2*math.Pi*220*float64(i)/16000))
		binary.LittleEndian.PutUint16(b[2*i:], uint16(v))
	}
	return b
}

func TestFullCallOverWebSocket(t *testing.T) {
	r := newRig(t, nil)
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	c, err := ws.Dial(ctx, r.url, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	var (
		mu         sync.Mutex
		gotReady   bool
		transcript []string
		events     = map[string]bool{}
		audioBytes int
	)
	done := make(chan struct{})
	go func() {
		defer close(done)
		for {
			op, data, err := c.ReadMessage()
			if err != nil {
				return
			}
			mu.Lock()
			if op == ws.OpBinary {
				audioBytes += len(data)
				if len(data) != 640 {
					t.Errorf("agent frame is %d bytes, want 640", len(data))
				}
			} else {
				var m struct {
					Type  string          `json:"type"`
					Role  string          `json:"role"`
					Text  string          `json:"text"`
					Event json.RawMessage `json:"event"`
				}
				_ = json.Unmarshal(data, &m)
				switch m.Type {
				case "ready":
					gotReady = true
				case "transcript":
					transcript = append(transcript, m.Role+": "+m.Text)
				case "event":
					var e struct{ Type string }
					_ = json.Unmarshal(m.Event, &e)
					events[e.Type] = true
				}
			}
			mu.Unlock()
		}
	}()

	// 0.6 s of "speech", then 1.8 s of silence, paced in real time (20 ms).
	loud, quiet := tone(320, 9000), make([]byte, 640)
	tick := time.NewTicker(20 * time.Millisecond)
	defer tick.Stop()
	for i := 0; i < 120; i++ {
		<-tick.C
		b := quiet
		if i < 30 {
			b = loud
		}
		if err := c.WriteBinary(b); err != nil {
			t.Fatal(err)
		}
	}
	// Wait for the reply to drain (two sentences x 100 ms plus pacing).
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		mu.Lock()
		n := len(transcript)
		mu.Unlock()
		if n >= 2 {
			break
		}
		time.Sleep(50 * time.Millisecond)
	}
	_ = c.WriteText(`{"type":"hangup"}`)
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("server did not close the socket after hangup")
	}

	mu.Lock()
	defer mu.Unlock()
	if !gotReady {
		t.Error("no ready message")
	}
	if len(transcript) < 2 || transcript[0] != "user: hello there" || !strings.HasPrefix(transcript[1], "agent: You said hello there") {
		t.Errorf("transcript = %q", transcript)
	}
	if audioBytes < 640*5 {
		t.Errorf("only %d agent audio bytes received", audioBytes)
	}
	for _, want := range []string{"VADSpeechStart", "VADSpeechEnd", "TurnCommitted", "TTSFirstAudio"} {
		if !events[want] {
			t.Errorf("missing event %q (have %v)", want, events)
		}
	}
	if got := r.llm.reqs.Load(); got != 1 {
		t.Errorf("LLM called %d times, want 1", got)
	}
	if !r.asr.closed.Load() {
		t.Error("ASR not closed at call end")
	}
}

func TestConcurrentCallLimit(t *testing.T) {
	r := newRig(t, nil)
	ctx := context.Background()
	c1, err := ws.Dial(ctx, r.url, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer c1.Close()
	// wait for ready so the slot is certainly held
	_, _, _ = c1.ReadMessage()
	if _, err := ws.Dial(ctx, r.url, nil); err == nil {
		t.Fatal("second concurrent call was accepted with MaxCalls=1")
	}
}

func TestTokenRequired(t *testing.T) {
	r := newRig(t, func(c *Config) { c.Token = "s3cret" })
	if _, err := ws.Dial(context.Background(), r.url, nil); err == nil {
		t.Fatal("call accepted without token")
	}
	if _, err := ws.Dial(context.Background(), r.url+"?token=wrong", nil); err == nil {
		t.Fatal("call accepted with wrong token")
	}
	c, err := ws.Dial(context.Background(), r.url+"?token=s3cret", nil)
	if err != nil {
		t.Fatalf("valid token rejected: %v", err)
	}
	c.Close()
}

func TestASRUnavailableReportsErrorAndCloses(t *testing.T) {
	r := newRig(t, func(c *Config) {
		c.NewASR = func(context.Context) (ASR, error) { return nil, errors.New("boom") }
	})
	c, err := ws.Dial(context.Background(), r.url, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	_ = c.SetReadDeadline(time.Now().Add(3 * time.Second))
	var sawErr bool
	for {
		op, data, err := c.ReadMessage()
		if err != nil {
			break
		}
		if op == ws.OpText && strings.Contains(string(data), `"error"`) {
			sawErr = true
		}
	}
	if !sawErr {
		t.Error("client never received an error message")
	}
	// The slot must be released.
	time.Sleep(100 * time.Millisecond)
	if len(r.live.sem) != 0 {
		t.Error("call slot leaked after ASR failure")
	}
}

func TestCallEndsWhenClientDisconnects(t *testing.T) {
	r := newRig(t, nil)
	c, err := ws.Dial(context.Background(), r.url, nil)
	if err != nil {
		t.Fatal(err)
	}
	_, _, _ = c.ReadMessage()
	_ = c.WriteBinary(tone(320, 9000))
	c.Close()
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) && !r.asr.closed.Load() {
		time.Sleep(20 * time.Millisecond)
	}
	if !r.asr.closed.Load() {
		t.Fatal("call not torn down after client disconnect")
	}
	time.Sleep(50 * time.Millisecond)
	if len(r.live.sem) != 0 {
		t.Error("call slot leaked after disconnect")
	}
}

// blipCall speaks, waits for the turn to commit, then injects a ~40 ms click
// while the (slow) LLM is still generating. It reports whether the reply was
// cancelled and whether the agent still answered.
func blipCall(t *testing.T, minSpeechMs int) (cancelled, answered bool) {
	t.Helper()
	r := newRig(t, func(c *Config) { c.Experiment.VAD.MinSpeechMs = minSpeechMs })
	r.llm.delay = 600 * time.Millisecond
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	c, err := ws.Dial(ctx, r.url, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	var committed, gotCancel, gotAgent atomic.Bool
	go func() {
		for {
			op, data, err := c.ReadMessage()
			if err != nil {
				return
			}
			if op != ws.OpText {
				continue
			}
			var m struct {
				Type  string `json:"type"`
				Role  string `json:"role"`
				Event struct {
					Type string `json:"type"`
				} `json:"event"`
			}
			_ = json.Unmarshal(data, &m)
			switch {
			case m.Type == "event" && m.Event.Type == "TurnCommitted":
				committed.Store(true)
			case m.Type == "event" && m.Event.Type == "TTSCancelled":
				gotCancel.Store(true)
			case m.Type == "transcript" && m.Role == "agent":
				gotAgent.Store(true)
			}
		}
	}()

	loud, quiet := tone(320, 9000), make([]byte, 640)
	tick := time.NewTicker(20 * time.Millisecond)
	defer tick.Stop()
	clicked := false
	for i := 0; i < 200; i++ {
		<-tick.C
		b := quiet
		switch {
		case i < 30:
			b = loud
		case committed.Load() && !clicked:
			clicked = true
			b = loud // one 20 ms frame: shorter than the 96 ms confirmation
		}
		if err := c.WriteBinary(b); err != nil {
			t.Fatal(err)
		}
		if gotAgent.Load() {
			break
		}
	}
	// Let any in-flight events arrive.
	time.Sleep(200 * time.Millisecond)
	_ = c.WriteText(`{"type":"hangup"}`)
	return gotCancel.Load(), gotAgent.Load()
}

func TestClickDuringThinkingDoesNotCancelReply(t *testing.T) {
	cancelled, answered := blipCall(t, 96)
	if cancelled {
		t.Error("a 20 ms click cancelled the generation despite min speech confirmation")
	}
	if !answered {
		t.Error("agent never answered")
	}
}

func TestWithoutMinSpeechAClickCancelsReply(t *testing.T) {
	// Documents the failure the confirmation exists to prevent.
	cancelled, _ := blipCall(t, 0)
	if !cancelled {
		t.Error("expected the click to cancel the generation when min speech is 0")
	}
}

type warmTTS struct {
	toneTTS
	warmed atomic.Int32
}

func (w *warmTTS) Warm(context.Context) error { w.warmed.Add(1); return nil }

func TestTTSIsWarmedWhenCallStarts(t *testing.T) {
	w := &warmTTS{}
	r := newRig(t, func(c *Config) { c.TTS = w })
	c, err := ws.Dial(context.Background(), r.url, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	_, _, _ = c.ReadMessage() // ready
	deadline := time.Now().Add(2 * time.Second)
	for w.warmed.Load() == 0 && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}
	if w.warmed.Load() != 1 {
		t.Fatalf("Warm called %d times, want 1", w.warmed.Load())
	}
}
