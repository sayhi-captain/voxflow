package openai

import (
	"compress/gzip"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/sayhi-captain/voxflow/internal/provider"
)

func collect(t *testing.T, l *LLM, req provider.LLMRequest) (text string, final bool, err error) {
	t.Helper()
	ch := make(chan provider.LLMChunk, 64)
	if e := l.Generate(context.Background(), req, func(c provider.LLMChunk) { ch <- c }); e != nil {
		t.Fatal(e)
	}
	for {
		select {
		case c := <-ch:
			text += c.Text
			if c.Err != nil {
				return text, false, c.Err
			}
			if c.Final {
				return text, true, nil
			}
		case <-time.After(3 * time.Second):
			t.Fatal("timed out")
		}
	}
}

func sse(w http.ResponseWriter, lines ...string) {
	w.Header().Set("Content-Type", "text/event-stream")
	for _, l := range lines {
		fmt.Fprintf(w, "%s\n\n", l)
		w.(http.Flusher).Flush()
	}
}

func TestStreamsDeltasAndSendsExpectedRequest(t *testing.T) {
	var gotAuth, gotPath string
	var gotBody chatRequest
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotAuth, gotPath = r.Header.Get("Authorization"), r.URL.Path
		_ = json.NewDecoder(r.Body).Decode(&gotBody)
		sse(w,
			`data: {"choices":[{"delta":{"role":"assistant"}}]}`,
			`data: {"choices":[{"delta":{"content":"Hello"}}]}`,
			`: keepalive comment`,
			`data: {"choices":[{"delta":{"content":", world"}}]}`,
			`data: {"choices":[{"delta":{},"finish_reason":"stop"}]}`,
			`data: [DONE]`)
	}))
	defer srv.Close()
	l, err := New(Config{APIKey: "sk-test", Model: "m-1", BaseURL: srv.URL})
	if err != nil {
		t.Fatal(err)
	}
	text, final, err := collect(t, l, provider.LLMRequest{
		System: "be brief",
		History: []provider.Message{
			{Role: "user", Content: "hi"}, {Role: "assistant", Content: "hello"}, {Role: "user", Content: "weather?"},
		},
	})
	if err != nil || !final || text != "Hello, world" {
		t.Fatalf("text=%q final=%v err=%v", text, final, err)
	}
	if gotAuth != "Bearer sk-test" || gotPath != "/chat/completions" {
		t.Fatalf("auth=%q path=%q", gotAuth, gotPath)
	}
	if !gotBody.Stream || gotBody.Model != "m-1" || len(gotBody.Messages) != 4 ||
		gotBody.Messages[0] != (chatMessage{"system", "be brief"}) || gotBody.Messages[3] != (chatMessage{"user", "weather?"}) {
		t.Fatalf("body = %+v", gotBody)
	}
}

func TestUserTextFallbackWhenNoHistory(t *testing.T) {
	var body chatRequest
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewDecoder(r.Body).Decode(&body)
		sse(w, `data: [DONE]`)
	}))
	defer srv.Close()
	l, _ := New(Config{APIKey: "k", Model: "m", BaseURL: srv.URL})
	collect(t, l, provider.LLMRequest{UserText: "just text"})
	if len(body.Messages) != 1 || body.Messages[0].Content != "just text" {
		t.Fatalf("messages = %+v", body.Messages)
	}
}

func TestHTTPErrorAndMidStreamErrorAndEarlyEOF(t *testing.T) {
	cases := map[string]struct {
		handler http.HandlerFunc
		want    string
	}{
		"401": {func(w http.ResponseWriter, r *http.Request) {
			http.Error(w, `{"error":{"message":"bad key"}}`, http.StatusUnauthorized)
		}, "401"},
		"in-stream error": {func(w http.ResponseWriter, r *http.Request) {
			sse(w, `data: {"error":{"message":"overloaded"}}`)
		}, "overloaded"},
		"truncated": {func(w http.ResponseWriter, r *http.Request) {
			sse(w, `data: {"choices":[{"delta":{"content":"partial"}}]}`)
		}, "ended early"},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			srv := httptest.NewServer(tc.handler)
			defer srv.Close()
			l, _ := New(Config{APIKey: "k", Model: "m", BaseURL: srv.URL})
			_, final, err := collect(t, l, provider.LLMRequest{UserText: "x"})
			if final || err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("final=%v err=%v, want error containing %q", final, err, tc.want)
			}
		})
	}
}

func TestCancelStopsStreamAndSilencesSink(t *testing.T) {
	serverSawCancel := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		sse(w, `data: {"choices":[{"delta":{"content":"one"}}]}`)
		<-r.Context().Done() // hold the stream open until the client goes away
		close(serverSawCancel)
	}))
	defer srv.Close()
	l, _ := New(Config{APIKey: "k", Model: "m", BaseURL: srv.URL})
	ctx, cancel := context.WithCancel(context.Background())
	got := make(chan provider.LLMChunk, 8)
	if err := l.Generate(ctx, provider.LLMRequest{UserText: "x"}, func(c provider.LLMChunk) { got <- c }); err != nil {
		t.Fatal(err)
	}
	if c := <-got; c.Text != "one" {
		t.Fatalf("first chunk = %+v", c)
	}
	cancel()
	select {
	case <-serverSawCancel:
	case <-time.After(3 * time.Second):
		t.Fatal("server never saw the request cancelled")
	}
	select {
	case c := <-got:
		t.Fatalf("sink called after cancel: %+v", c)
	case <-time.After(100 * time.Millisecond):
	}
}

func TestNewValidates(t *testing.T) {
	if _, err := New(Config{Model: "m"}); err == nil {
		t.Fatal("missing key accepted")
	}
	if _, err := New(Config{APIKey: "k"}); err == nil || !strings.Contains(err.Error(), "OPENAI_MODEL") {
		t.Fatalf("err = %v", err)
	}
}

func TestWarmThenGenerateReusesConnectionAndReportsTiming(t *testing.T) {
	var models, chats int
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/models":
			models++
			if r.Header.Get("Authorization") != "Bearer k" {
				w.WriteHeader(http.StatusUnauthorized)
				return
			}
			fmt.Fprint(w, `{"data":[]}`)
		case "/chat/completions":
			chats++
			time.Sleep(30 * time.Millisecond)
			sse(w, `data: {"choices":[{"delta":{"content":"Hi."}}]}`, `data: [DONE]`)
		}
	}))
	defer srv.Close()

	timings := make(chan Timing, 1)
	l, err := New(Config{APIKey: "k", Model: "m", BaseURL: srv.URL, Client: &http.Client{Transport: &http.Transport{}},
		OnTiming: func(tm Timing) { timings <- tm }})
	if err != nil {
		t.Fatal(err)
	}
	if err := l.Warm(context.Background()); err != nil {
		t.Fatal(err)
	}
	if _, final, err := collect(t, l, provider.LLMRequest{UserText: "x"}); err != nil || !final {
		t.Fatalf("final=%v err=%v", final, err)
	}
	select {
	case tm := <-timings:
		if !tm.ReusedConn {
			t.Error("request did not reuse the warmed connection")
		}
		if tm.FirstToken < 30*time.Millisecond || tm.FirstToken > tm.Total || tm.Status != 200 || !tm.CompletedOK {
			t.Errorf("implausible timing: %+v", tm)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("no timing reported")
	}
	if models != 1 || chats != 1 {
		t.Errorf("models=%d chats=%d", models, chats)
	}
}

func TestRequestsIdentityEncodingAndDecodesStrayGzip(t *testing.T) {
	var enc string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		enc = r.Header.Get("Accept-Encoding")
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Content-Encoding", "gzip") // server ignores identity
		zw := gzip.NewWriter(w)
		fmt.Fprint(zw, "data: {\"choices\":[{\"delta\":{\"content\":\"zipped\"}}]}\n\ndata: [DONE]\n\n")
		zw.Close()
	}))
	defer srv.Close()
	l, err := New(Config{APIKey: "k", Model: "m", BaseURL: srv.URL})
	if err != nil {
		t.Fatal(err)
	}
	text, final, err := collect(t, l, provider.LLMRequest{UserText: "x"})
	if err != nil || !final || text != "zipped" {
		t.Fatalf("text=%q final=%v err=%v", text, final, err)
	}
	if enc != "identity" {
		t.Errorf("Accept-Encoding = %q, want identity", enc)
	}
}
