package openaitts

import (
	"context"
	"encoding/binary"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"
	"time"

	"github.com/sayhi-captain/voxflow/internal/provider"
)

func collect(t *testing.T, url string, texts ...string) (pcm int, firsts int, finals int, err error) {
	t.Helper()
	tts, e := New(Config{APIKey: "k", URL: url})
	if e != nil {
		t.Fatal(e)
	}
	var mu sync.Mutex
	done := make(chan struct{})
	in, e := tts.Open(context.Background(), provider.TTSRequest{}, func(a provider.TTSAudio) {
		mu.Lock()
		defer mu.Unlock()
		pcm += len(a.PCM)
		if a.First {
			firsts++
		}
		if a.Final {
			finals++
			err = a.Err
			close(done)
		}
	})
	if e != nil {
		t.Fatal(e)
	}
	for i, s := range texts {
		_ = in.Push(s, i == len(texts)-1)
	}
	select {
	case <-done:
	case <-time.After(3 * time.Second):
		t.Fatal("timeout waiting for Final")
	}
	mu.Lock()
	defer mu.Unlock()
	return
}

func TestSynthesizeResamplesTo16k(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer k" {
			http.Error(w, "no", 401)
			return
		}
		b := make([]byte, 2*2400) // 100 ms @ 24 kHz
		for i := 0; i < 2400; i++ {
			binary.LittleEndian.PutUint16(b[2*i:], uint16(int16(3000)))
		}
		w.Write(b[:1001]) // split mid-sample on purpose
		w.(http.Flusher).Flush()
		w.Write(b[1001:])
	}))
	defer srv.Close()
	pcm, firsts, finals, err := collect(t, srv.URL, "Hello there.", "Second sentence.")
	if err != nil || finals != 1 || firsts != 1 {
		t.Fatalf("err=%v finals=%d firsts=%d", err, finals, firsts)
	}
	if pcm < 3000 || pcm > 3400 { // 2 x 100 ms @ 16 kHz = 3200
		t.Fatalf("pcm samples = %d, want ~3200", pcm)
	}
}

func TestHTTPErrorSurfaces(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { http.Error(w, "bad voice", 400) }))
	defer srv.Close()
	if _, _, _, err := collect(t, srv.URL, "hi"); err == nil {
		t.Fatal("want error")
	}
}
