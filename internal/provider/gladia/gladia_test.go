package gladia

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/sayhi-captain/voxflow/internal/clock"
	"github.com/sayhi-captain/voxflow/internal/ws"
)

func TestDialStreamAndClose(t *testing.T) {
	var (
		mu             sync.Mutex
		gotAPIKey      string
		gotInit        initRequest
		gotBinary      []byte
		sawFinalizeMsg bool
		sawStopMsg     bool
		wsConnected    = make(chan struct{})
	)

	up := ws.Upgrader{}
	var srv *httptest.Server
	srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v2/live":
			mu.Lock()
			gotAPIKey = r.Header.Get("x-gladia-key")
			_ = json.NewDecoder(r.Body).Decode(&gotInit)
			mu.Unlock()
			wsURL := "ws" + strings.TrimPrefix(srv.URL, "http") + "/ws"
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(initResponse{ID: "sess-1", URL: wsURL})
		case "/ws":
			c, err := up.Accept(w, r)
			if err != nil {
				return
			}
			defer func() { _ = c.Close() }()
			close(wsConnected)
			// Emit partial (English) then final (Chinese) to verify code-switching metadata.
			_ = c.WriteText(`{"type":"transcript","data":{"is_final":false,"utterance":{"text":"Hello","start":0.1,"end":0.4,"language":"en","confidence":0.91}}}`)
			_ = c.WriteText(`{"type":"transcript","data":{"is_final":true,"utterance":{"text":"你好世界","start":0.5,"end":1.2,"language":"zh","confidence":0.97}}}`)
			for {
				op, data, err := c.ReadMessage()
				if err != nil {
					return
				}
				if op == ws.OpBinary {
					mu.Lock()
					gotBinary = append(gotBinary, data...)
					mu.Unlock()
				} else if op == ws.OpText && strings.Contains(string(data), "finalize") {
					mu.Lock()
					sawFinalizeMsg = true
					mu.Unlock()
				} else if op == ws.OpText && strings.Contains(string(data), "stop_recording") {
					mu.Lock()
					sawStopMsg = true
					mu.Unlock()
					return
				}
			}
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	asr, err := Dial(context.Background(), Config{
		APIKey:   "test-gladia-key",
		Language: "multi",
		URL:      srv.URL + "/v2/live",
	})
	if err != nil {
		t.Fatalf("Dial failed: %v", err)
	}

	select {
	case <-wsConnected:
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for ws upgrade")
	}

	if err := asr.Push([]byte{1, 2, 3, 4}, 0); err != nil {
		t.Fatalf("Push failed: %v", err)
	}
	// Finalize must be a safe no-op that does not close the stream.
	if err := asr.Finalize(context.Background()); err != nil {
		t.Fatalf("Finalize failed: %v", err)
	}

	r1 := <-asr.Results()
	if r1.Final || r1.Text != "Hello" || r1.Language != "en" || r1.StartSamples != int64(0.1*clock.SampleRate) {
		t.Fatalf("unexpected partial result: %+v", r1)
	}
	r2 := <-asr.Results()
	if !r2.Final || r2.Text != "你好世界" || r2.Language != "zh" || r2.Confidence != 0.97 {
		t.Fatalf("unexpected final result: %+v", r2)
	}

	if err := asr.Close(); err != nil {
		t.Fatalf("Close failed: %v", err)
	}

	// Wait briefly for server goroutine to record stop_recording.
	time.Sleep(30 * time.Millisecond)
	mu.Lock()
	defer mu.Unlock()
	if gotAPIKey != "test-gladia-key" {
		t.Fatalf("x-gladia-key = %q, want %q", gotAPIKey, "test-gladia-key")
	}
	if gotInit.Encoding != "wav/pcm" || gotInit.SampleRate != clock.SampleRate || gotInit.BitDepth != 16 || gotInit.Channels != 1 {
		t.Fatalf("unexpected init audio config: %+v", gotInit)
	}
	if !gotInit.LanguageConfig.CodeSwitching || len(gotInit.LanguageConfig.Languages) != 0 {
		t.Fatalf("multi should enable code_switching with empty languages, got %+v", gotInit.LanguageConfig)
	}
	if !gotInit.MessagesConfig.ReceivePartialTranscripts || !gotInit.MessagesConfig.ReceiveFinalTranscripts {
		t.Fatalf("expected partial and final transcripts enabled, got %+v", gotInit.MessagesConfig)
	}
	if len(gotBinary) != 4 {
		t.Fatalf("got %d binary bytes, want 4", len(gotBinary))
	}
	if !sawFinalizeMsg {
		t.Fatal("expected finalize message on Finalize")
	}
	if !sawStopMsg {
		t.Fatal("expected stop_recording message on Close")
	}
}

func TestBuildLanguageConfig(t *testing.T) {
	mc := buildLanguageConfig("multi")
	if !mc.CodeSwitching || len(mc.Languages) != 0 {
		t.Fatalf("multi config = %+v, want code_switching=true, languages=[]", mc)
	}
	zh := buildLanguageConfig("zh-CN")
	if zh.CodeSwitching || len(zh.Languages) != 1 || zh.Languages[0] != "zh" {
		t.Fatalf("zh-CN config = %+v, want code_switching=false, languages=[zh]", zh)
	}
	en := buildLanguageConfig("en-US")
	if en.CodeSwitching || len(en.Languages) != 1 || en.Languages[0] != "en" {
		t.Fatalf("en-US config = %+v, want code_switching=false, languages=[en]", en)
	}
}

func TestDialInitHTTPError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		http.Error(w, "invalid api key", http.StatusUnauthorized)
	}))
	defer srv.Close()

	_, err := Dial(context.Background(), Config{
		APIKey: "bad-key",
		URL:    srv.URL + "/v2/live",
	})
	if err == nil || !strings.Contains(err.Error(), "HTTP 401") {
		t.Fatalf("expected HTTP 401 error, got %v", err)
	}
}
