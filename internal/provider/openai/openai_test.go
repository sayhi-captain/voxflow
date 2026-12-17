package openai

import (
	"bytes"
	"compress/gzip"
	"context"
	"encoding/json"
	"fmt"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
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

type decodedReq struct {
	Model              string         `json:"model"`
	Messages           []chatMessage  `json:"messages"`
	Stream             bool           `json:"stream"`
	ReasoningEffort    string         `json:"reasoning_effort"`
	Thinking           map[string]any `json:"thinking"`
	EnableThinking     *bool          `json:"enable_thinking"`
	Reasoning          map[string]any `json:"reasoning"`
	ChatTemplateKwargs map[string]any `json:"chat_template_kwargs"`
}

func TestStreamsDeltasAndSendsExpectedRequest(t *testing.T) {
	var gotAuth, gotPath string
	var gotBody decodedReq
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
	var body decodedReq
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

func TestDisablesThinkingByDialectAndTracksReasoningTiming(t *testing.T) {
	var gotBody []decodedReq
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req decodedReq
		_ = json.NewDecoder(r.Body).Decode(&req)
		gotBody = append(gotBody, req)
		sse(w,
			`data: {"choices":[{"delta":{"reasoning_content":"hmm"}}]}`,
			`data: {"choices":[{"delta":{"content":"Hi."}}]}`,
			`data: [DONE]`)
	}))
	defer srv.Close()

	timings := make(chan Timing, 2)
	lDefault, _ := New(Config{APIKey: "k", Model: "m", BaseURL: srv.URL, Provider: "deepseek", OnTiming: func(tm Timing) { timings <- tm }})
	if _, final, err := collect(t, lDefault, provider.LLMRequest{UserText: "x"}); err != nil || !final {
		t.Fatalf("default call failed: final=%v err=%v", final, err)
	}
	tm := <-timings
	if !tm.ReasoningSeen {
		t.Error("expected ReasoningSeen=true when reasoning_content arrives")
	}
	if tm.Dialect != DialectThinkingObj || tm.ThinkingParam != "thinking.type=disabled" {
		t.Errorf("dialect=%q param=%q", tm.Dialect, tm.ThinkingParam)
	}

	lEnabled, _ := New(Config{APIKey: "k", Model: "m", BaseURL: srv.URL, Provider: "deepseek", EnableThinking: true})
	if _, final, err := collect(t, lEnabled, provider.LLMRequest{UserText: "x"}); err != nil || !final {
		t.Fatalf("enabled call failed: final=%v err=%v", final, err)
	}

	if len(gotBody) != 2 {
		t.Fatalf("got %d requests, want 2", len(gotBody))
	}
	if gotBody[0].Thinking["type"] != "disabled" {
		t.Fatalf("default request thinking = %+v, want disabled", gotBody[0].Thinking)
	}
	if gotBody[1].Thinking != nil {
		t.Fatalf("EnableThinking=true request thinking = %+v, want omitted", gotBody[1].Thinking)
	}
}

func TestThinkingControllerDialectsAndExtraBody(t *testing.T) {
	mkURL := func(host string) string { return "https" + "://" + host + "/v1" }
	cases := []struct {
		name     string
		provider string
		host     string
		wantDia  Dialect
		wantDesc string
	}{
		{"deepseek_host", "", "api.deepseek.com", DialectThinkingObj, "thinking.type=disabled"},
		{"ark_provider", "ark", "custom.local", DialectThinkingObj, "thinking.type=disabled"},
		{"dashscope_host", "", "dashscope.aliyuncs.com", DialectDashScope, "enable_thinking=false"},
		{"openrouter_host", "", "openrouter.ai", DialectOpenRouter, "reasoning.enabled=false"},
		{"groq_host", "", "api.groq.com", DialectStrictLowOnly, "reasoning_effort=low"},
		{"vllm_provider", "vllm", "127.0.0.1:8000", DialectSelfHosted, "chat_template_kwargs.enable_thinking=false"},
		{"openai_default", "", "api.openai.com", DialectOpenAI, "reasoning_effort=none"},
		{"none_provider", "none", "api.openai.com", DialectNone, "omitted"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ctrl := NewThinkingController(WithProvider(tc.provider), WithBaseURL(mkURL(tc.host)))
			if ctrl.Dialect() != tc.wantDia {
				t.Fatalf("Dialect() = %q, want %q", ctrl.Dialect(), tc.wantDia)
			}
			payload := map[string]any{"model": "x"}
			got := ctrl.Apply("k", payload)
			if got != tc.wantDesc {
				t.Fatalf("Apply() = %q, want %q (payload=%v)", got, tc.wantDesc, payload)
			}
		})
	}

	// ExtraBody must copy map on entry and override default dialect.
	eb := map[string]any{"custom_flag": true}
	ctrl := NewThinkingController(WithProvider("openai"), WithExtraBody(eb))
	eb["custom_flag"] = false
	payload := map[string]any{}
	if got := ctrl.Apply("k", payload); got != "extra_body_override" {
		t.Fatalf("Apply = %q", got)
	}
	if payload["custom_flag"] != true {
		t.Fatalf("ExtraBody was not copied defensively: %v", payload)
	}
}

func TestHTTP400AutomaticThinkingFallback(t *testing.T) {
	var attempts atomic.Int32
	var seenParams []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		attempts.Add(1)
		var body decodedReq
		_ = json.NewDecoder(r.Body).Decode(&body)
		seenParams = append(seenParams, body.ReasoningEffort)
		if body.ReasoningEffort == "none" {
			http.Error(w, `{"error":{"message":"invalid reasoning_effort value: none"}}`, http.StatusBadRequest)
			return
		}
		if body.ReasoningEffort == "minimal" {
			http.Error(w, `{"error":{"message":"unrecognized request argument: reasoning_effort"}}`, http.StatusBadRequest)
			return
		}
		sse(w, `data: {"choices":[{"delta":{"content":"Recovered."}}]}`, `data: [DONE]`)
	}))
	defer srv.Close()

	l, err := New(Config{APIKey: "k", Model: "m", BaseURL: srv.URL, Provider: "openai"})
	if err != nil {
		t.Fatal(err)
	}
	text, final, err := collect(t, l, provider.LLMRequest{UserText: "hi"})
	if err != nil || !final || text != "Recovered." {
		t.Fatalf("text=%q final=%v err=%v", text, final, err)
	}
	if got := attempts.Load(); got != 3 {
		t.Fatalf("attempts = %d, want 3 (none -> minimal -> omit)", got)
	}
	if strings.Join(seenParams, ",") != "none,minimal," {
		t.Fatalf("seenParams = %v", seenParams)
	}
	// Next request should remember FallbackOmit and succeed on attempt 1.
	if _, final, err := collect(t, l, provider.LLMRequest{UserText: "hi2"}); err != nil || !final {
		t.Fatalf("second call failed: final=%v err=%v", final, err)
	}
	if got := attempts.Load(); got != 4 {
		t.Fatalf("total attempts = %d, want 4 (cached omit)", got)
	}
}

func TestReasoningTimePreservedOnCancel(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		sse(w, `data: {"choices":[{"delta":{"reasoning_content":"thinking..."}}]}`)
		<-r.Context().Done()
	}))
	defer srv.Close()

	timings := make(chan Timing, 1)
	l, _ := New(Config{APIKey: "k", Model: "m", BaseURL: srv.URL, OnTiming: func(tm Timing) { timings <- tm }})
	ctx, cancel := context.WithCancel(context.Background())
	if err := l.Generate(ctx, provider.LLMRequest{UserText: "x"}, func(provider.LLMChunk) {}); err != nil {
		t.Fatal(err)
	}
	time.Sleep(40 * time.Millisecond)
	cancel()

	select {
	case tm := <-timings:
		if !tm.ReasoningSeen {
			t.Fatal("expected ReasoningSeen=true")
		}
		if tm.ReasoningTime <= 0 {
			t.Fatalf("ReasoningTime = %v, want > 0 even when cancelled mid-reasoning", tm.ReasoningTime)
		}
		if tm.CancelStage != "llm_reasoning" {
			t.Fatalf("CancelStage = %q, want llm_reasoning", tm.CancelStage)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("no timing reported on cancel")
	}
}

func TestConfigLogValueRedactsAPIKey(t *testing.T) {
	var buf bytes.Buffer
	logger := slog.New(slog.NewTextHandler(&buf, nil))
	cfg := Config{APIKey: "sk-super-secret-value", Model: "gpt-4o", BaseURL: DefaultBaseURL}
	logger.LogAttrs(context.Background(), slog.LevelInfo, "config_check", slog.Any("cfg", cfg))
	out := buf.String()
	if strings.Contains(out, "sk-super-secret-value") {
		t.Fatalf("APIKey leaked in log output: %s", out)
	}
	if !strings.Contains(out, "[redacted]") {
		t.Fatalf("expected [redacted] in log output: %s", out)
	}
}
