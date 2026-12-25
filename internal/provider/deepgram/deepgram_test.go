package deepgram

import (
	"context"
	"net/http"
	"net/http/httptest"
	"net/url"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/sayhi-captain/voxflow/internal/ws"
)

type fake struct {
	mu       sync.Mutex
	query    map[string][]string
	auth     string
	audio    int
	controls []string
}

func (f *fake) handler(_ *testing.T) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		c, err := (&ws.Upgrader{}).Accept(w, r)
		if err != nil {
			return
		}
		defer func() { _ = c.Close() }()
		f.mu.Lock()
		f.query, f.auth = r.URL.Query(), r.Header.Get("Authorization")
		f.mu.Unlock()
		for {
			op, data, err := c.ReadMessage()
			if err != nil {
				return
			}
			f.mu.Lock()
			if op == ws.OpBinary {
				f.audio += len(data)
			} else {
				f.controls = append(f.controls, string(data))
			}
			f.mu.Unlock()
			if op == ws.OpBinary && len(data) == 4 {
				_ = c.WriteText(`{"type":"Results","start":1.0,"duration":0.5,"is_final":false,"channel":{"alternatives":[{"transcript":"hello wor"}]}}`)
			}
			if string(data) == `{"type":"Finalize"}` {
				_ = c.WriteText(`{"type":"Metadata","request_id":"x"}`)
				_ = c.WriteText(`{"type":"Results","start":1.0,"duration":1.25,"is_final":true,"from_finalize":true,"channel":{"alternatives":[{"transcript":"hello world"}]}}`)
				_ = c.WriteText(`{"type":"Results","start":2.0,"duration":0.1,"is_final":true,"channel":{"alternatives":[{"transcript":""}]}}`)
			}
		}
	}
}

func TestStreamFinalizeAndResults(t *testing.T) {
	f := &fake{}
	srv := httptest.NewServer(f.handler(t))
	defer srv.Close()

	a, err := Dial(context.Background(), Config{APIKey: "k123", URL: "ws" + strings.TrimPrefix(srv.URL, "http")})
	if err != nil {
		t.Fatal(err)
	}
	if err := a.Push([]byte{1, 2, 3, 4}, 0); err != nil {
		t.Fatal(err)
	}
	if err := a.Finalize(context.Background()); err != nil {
		t.Fatal(err)
	}

	recv := func() (r struct {
		Text  string
		Final bool
		S, E  int64
	}) {
		select {
		case x := <-a.Results():
			r.Text, r.Final, r.S, r.E = x.Text, x.Final, x.StartSamples, x.EndSamples
		case <-time.After(2 * time.Second):
			t.Fatal("timed out waiting for result")
		}
		return
	}
	if r := recv(); r.Text != "hello wor" || r.Final || r.S != 16000 || r.E != 24000 {
		t.Fatalf("interim = %+v", r)
	}
	// Metadata and the empty-transcript result must be skipped.
	if r := recv(); r.Text != "hello world" || !r.Final || r.E != 36000 {
		t.Fatalf("final = %+v", r)
	}

	if err := a.Close(); err != nil && !strings.Contains(err.Error(), "closed") {
		t.Fatalf("close: %v", err)
	}
	if _, ok := <-a.Results(); ok {
		t.Fatal("results channel should be closed after Close")
	}
	if a.Err() != nil {
		t.Fatalf("clean close reported error: %v", a.Err())
	}

	f.mu.Lock()
	defer f.mu.Unlock()
	if f.auth != "Token k123" {
		t.Fatalf("auth = %q", f.auth)
	}
	for k, want := range map[string]string{
		"model": "nova-3", "encoding": "linear16", "sample_rate": "16000", "channels": "1",
		"interim_results": "true", "language": "en-US",
	} {
		if got := f.query[k]; len(got) != 1 || got[0] != want {
			t.Errorf("query %s = %v, want %s", k, got, want)
		}
	}
	if f.audio != 4 {
		t.Fatalf("audio bytes = %d", f.audio)
	}
	if len(f.controls) < 1 || f.controls[0] != `{"type":"Finalize"}` {
		t.Fatalf("controls = %v", f.controls)
	}
}

func TestDialRequiresKeyAndSurfacesHandshakeFailure(t *testing.T) {
	if _, err := Dial(context.Background(), Config{}); err == nil {
		t.Fatal("expected missing key error")
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		http.Error(w, "invalid credentials", http.StatusUnauthorized)
	}))
	defer srv.Close()
	_, err := Dial(context.Background(), Config{APIKey: "bad", URL: "ws" + strings.TrimPrefix(srv.URL, "http")})
	if err == nil || !strings.Contains(err.Error(), "401") {
		t.Fatalf("err = %v, want 401 surfaced", err)
	}
}

func TestServerDropIsReportedAndClosesResults(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		c, err := (&ws.Upgrader{}).Accept(w, r)
		if err != nil {
			return
		}
		_ = c.CloseWith(ws.CloseInternalFail, "boom")
	}))
	defer srv.Close()
	a, err := Dial(context.Background(), Config{APIKey: "k", URL: "ws" + strings.TrimPrefix(srv.URL, "http")})
	if err != nil {
		t.Fatal(err)
	}
	select {
	case _, ok := <-a.Results():
		if ok {
			t.Fatal("unexpected result")
		}
	case <-time.After(2 * time.Second):
		t.Fatal("results not closed after server close")
	}
	if a.Err() == nil {
		t.Fatal("abnormal close should be reported by Err()")
	}
}

func TestApplyLanguageQuery(t *testing.T) {
	cases := []struct {
		model     string
		lang      string
		wantLang  string
		wantHints []string
	}{
		{"nova-3", "", "en-US", nil},
		{"nova-3", "zh-CN", "zh-CN", nil},
		{"nova-3", "multi", "multi", nil},
		{"nova-3", "zh,en", "multi", []string{"zh", "en"}},
		{"nova-3", " zh , en ", "multi", []string{"zh", "en"}},
		{"nova-2", "zh,en", "multi", nil},
	}
	for _, tc := range cases {
		q := url.Values{}
		applyLanguageQuery(q, tc.model, tc.lang)
		if got := q.Get("language"); got != tc.wantLang {
			t.Errorf("model=%s lang=%q: language = %q, want %q", tc.model, tc.lang, got, tc.wantLang)
		}
		if got := q["language_hint"]; !reflect.DeepEqual(got, tc.wantHints) {
			t.Errorf("model=%s lang=%q: language_hint = %v, want %v", tc.model, tc.lang, got, tc.wantHints)
		}
	}
}

func TestParseResultLanguages(t *testing.T) {
	// Nova-3 language=multi returns languages inside channel.alternatives[0].
	r1, ok := parseResult([]byte(`{"type":"Results","start":0.0,"duration":0.5,"is_final":true,"channel":{"alternatives":[{"transcript":"Hello.","confidence":0.99,"languages":["en"]}]}}`))
	if !ok || r1.Language != "en" || r1.Text != "Hello." {
		t.Fatalf("r1 = (%+v, %v), want Language=en Text=Hello.", r1, ok)
	}
	// Explicit channel.detected_language takes precedence over alternatives[0].languages.
	r2, ok := parseResult([]byte(`{"type":"Results","start":0.5,"duration":0.5,"is_final":true,"channel":{"detected_language":"zh-CN","alternatives":[{"transcript":"你好","confidence":0.98,"languages":["zh"]}]}}`))
	if !ok || r2.Language != "zh-CN" || r2.Text != "你好" {
		t.Fatalf("r2 = (%+v, %v), want Language=zh-CN Text=你好", r2, ok)
	}
}

func TestASRFinalizeTimeoutClosesStalledStream(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		c, err := (&ws.Upgrader{}).Accept(w, r)
		if err != nil {
			return
		}
		defer func() { _ = c.Close() }()
		for {
			if _, _, err := c.ReadMessage(); err != nil {
				return
			}
			// Silently swallow Finalize without sending any response.
		}
	}))
	defer srv.Close()

	a, err := Dial(context.Background(), Config{
		APIKey:          "k",
		URL:             "ws" + strings.TrimPrefix(srv.URL, "http"),
		FinalizeTimeout: 60 * time.Millisecond,
		ReadTimeout:     -1,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = a.Close() }()

	if err := a.Finalize(context.Background()); err != nil {
		t.Fatal(err)
	}
	select {
	case _, ok := <-a.Results():
		if ok {
			t.Fatal("unexpected result from stalled server")
		}
	case <-time.After(2 * time.Second):
		t.Fatal("expected stalled ASR stream to close on finalize timeout")
	}
	if a.Err() == nil || !strings.Contains(a.Err().Error(), "finalize response timeout") {
		t.Fatalf("Err() = %v, want finalize response timeout", a.Err())
	}
}

func TestASRReadTimeoutAndPongKeepAlive(t *testing.T) {
	// Healthy server uses ws.Conn.ReadMessage, which automatically answers Ping
	// with Pong. Stream must stay open past ReadTimeout.
	healthySrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		c, err := (&ws.Upgrader{}).Accept(w, r)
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
	defer healthySrv.Close()

	a, err := Dial(context.Background(), Config{
		APIKey:            "k",
		URL:               "ws" + strings.TrimPrefix(healthySrv.URL, "http"),
		KeepAliveInterval: -1,
		ReadTimeout:       90 * time.Millisecond,
		FinalizeTimeout:   -1,
	})
	if err != nil {
		t.Fatal(err)
	}
	select {
	case <-a.Results():
		t.Fatalf("healthy stream closed prematurely: err=%v", a.Err())
	case <-time.After(180 * time.Millisecond):
	}
	_ = a.Close()
}

func TestASRServerErrorFrameClosesStream(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		c, err := (&ws.Upgrader{}).Accept(w, r)
		if err != nil {
			return
		}
		defer func() { _ = c.Close() }()
		_ = c.WriteText(`{"type":"Error","description":"stream session expired"}`)
		for {
			if _, _, err := c.ReadMessage(); err != nil {
				return
			}
		}
	}))
	defer srv.Close()

	a, err := Dial(context.Background(), Config{
		APIKey: "k",
		URL:    "ws" + strings.TrimPrefix(srv.URL, "http"),
	})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = a.Close() }()

	select {
	case _, ok := <-a.Results():
		if ok {
			t.Fatal("unexpected result")
		}
	case <-time.After(2 * time.Second):
		t.Fatal("expected stream to close after Error frame")
	}
	if a.Err() == nil || !strings.Contains(a.Err().Error(), "stream session expired") {
		t.Fatalf("Err() = %v, want stream session expired", a.Err())
	}
}
