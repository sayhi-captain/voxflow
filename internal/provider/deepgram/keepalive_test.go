package deepgram

import (
	"context"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/sayhi-captain/voxflow/internal/ws"
)

func TestApplyLanguageQueryFiltersUnsupportedHints(t *testing.T) {
	q := url.Values{}
	applyLanguageQuery(q, "nova-3", "zh,en,xx-invalid,zh-HK")
	if got := q.Get("language"); got != "multi" {
		t.Fatalf("language = %q, want multi", got)
	}
	hints := q["language_hint"]
	want := []string{"zh", "en", "zh-HK"}
	if len(hints) != len(want) {
		t.Fatalf("language_hint = %v, want %v", hints, want)
	}
	for i := range want {
		if hints[i] != want[i] {
			t.Fatalf("language_hint[%d] = %q, want %q", i, hints[i], want[i])
		}
	}
}

func TestKeepAliveSentOnIdleV1Listen(t *testing.T) {
	var (
		mu       sync.Mutex
		sawKA    bool
		kaSignal = make(chan struct{}, 1)
	)
	up := ws.Upgrader{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		c, err := up.Accept(w, r)
		if err != nil {
			return
		}
		defer func() { _ = c.Close() }()
		for {
			op, data, err := c.ReadMessage()
			if err != nil {
				return
			}
			if op == ws.OpText && strings.Contains(string(data), `"KeepAlive"`) {
				mu.Lock()
				sawKA = true
				mu.Unlock()
				select {
				case kaSignal <- struct{}{}:
				default:
				}
			}
		}
	}))
	defer srv.Close()

	asr, err := Dial(context.Background(), Config{
		APIKey:            "dg-test",
		Model:             "nova-3",
		Language:          "en-US",
		URL:               "ws" + strings.TrimPrefix(srv.URL, "http") + "/v1/listen",
		KeepAliveInterval: 25 * time.Millisecond,
	})
	if err != nil {
		t.Fatalf("Dial failed: %v", err)
	}
	defer func() { _ = asr.Close() }()

	select {
	case <-kaSignal:
	case <-time.After(500 * time.Millisecond):
		t.Fatal("timed out waiting for KeepAlive frame on idle /v1/listen")
	}
	mu.Lock()
	defer mu.Unlock()
	if !sawKA {
		t.Fatal("expected KeepAlive message")
	}
}

func TestSupportsKeepAlive(t *testing.T) {
	if !supportsKeepAlive(DefaultURL, "nova-3") {
		t.Fatal("nova-3 on /v1/listen should enable KeepAlive")
	}
	if supportsKeepAlive(DefaultFluxASRURL, "flux") {
		t.Fatal("flux on /v2/listen must NOT enable KeepAlive")
	}
	if supportsKeepAlive(DefaultFluxASRURL, "nova-3") {
		t.Fatal("/v2/listen must NOT enable KeepAlive")
	}
}
