// Command llmprobe measures streaming latency of an OpenAI-compatible chat
// endpoint outside the call path, so models, providers and settings can be
// compared in seconds without a microphone or a browser.
//
//	OPENAI_API_KEY=... OPENAI_BASE_URL=https://api.groq.com/openai/v1 \
//	  go run ./cmd/llmprobe -models llama-3.3-70b-versatile,llama-3.1-8b-instant -n 4 -encodings
//
// Per request it prints time to response headers, time to the first content
// token, total time, and when the first few deltas arrived. The first request
// of each variant is a warm-up and is excluded from the median.
package main

import (
	"context"
	"flag"
	"fmt"
	"net/http"
	"os"
	"sort"
	"strings"
	"time"

	"github.com/sayhi-captain/voxflow/internal/provider"
	"github.com/sayhi-captain/voxflow/internal/provider/openai"
)

type result struct {
	timing   openai.Timing
	arrivals []time.Duration // first deltas, from request start
	text     string
	err      error
}

func once(ctx context.Context, l *openai.LLM, prompt string, tm *openai.Timing) result {
	var r result
	done := make(chan struct{})
	t0 := time.Now()
	err := l.Generate(ctx, provider.LLMRequest{
		System:   "You are a friendly voice assistant on a phone call. Reply in one to three short spoken sentences, plain text.",
		UserText: prompt,
		History:  []provider.Message{{Role: "user", Content: prompt}},
	}, func(c provider.LLMChunk) {
		if c.Text != "" {
			if len(r.arrivals) < 4 {
				r.arrivals = append(r.arrivals, time.Since(t0))
			}
			r.text += c.Text
		}
		if c.Err != nil {
			r.err = c.Err
		}
		if c.Final || c.Err != nil {
			close(done)
		}
	})
	if err != nil {
		r.err = err
		return r
	}
	select {
	case <-done:
	case <-ctx.Done():
		r.err = ctx.Err()
	}
	// OnTiming fires from a deferred call after the final chunk; give it a moment.
	for i := 0; i < 50 && tm.Total == 0; i++ {
		time.Sleep(2 * time.Millisecond)
	}
	r.timing = *tm
	return r
}

func ms(d time.Duration) string { return fmt.Sprintf("%4d", d.Milliseconds()) }

func median(v []time.Duration) time.Duration {
	if len(v) == 0 {
		return 0
	}
	s := append([]time.Duration(nil), v...)
	sort.Slice(s, func(i, j int) bool { return s[i] < s[j] })
	return s[len(s)/2]
}

func main() {
	models := flag.String("models", os.Getenv("OPENAI_MODEL"), "comma-separated model ids")
	n := flag.Int("n", 4, "requests per variant (first is a warm-up)")
	prompt := flag.String("prompt", "What can you do for me?", "user message")
	enc := flag.Bool("encodings", false, "also test with gzip allowed (default is identity only)")
	gap := flag.Duration("gap", 1500*time.Millisecond, "pause between requests (free tiers rate-limit)")
	flag.Parse()

	key, base := os.Getenv("OPENAI_API_KEY"), os.Getenv("OPENAI_BASE_URL")
	if key == "" || *models == "" {
		_, _ = fmt.Fprintln(os.Stderr, "set OPENAI_API_KEY and OPENAI_MODEL (or -models); OPENAI_BASE_URL for non-OpenAI hosts")
		os.Exit(2)
	}
	variants := []bool{false}
	if *enc {
		variants = append(variants, true)
	}
	fmt.Printf("%-28s %-8s %5s %5s %6s %6s  first deltas (ms)\n", "model", "encoding", "run", "hdr", "token", "total")
	for _, m := range strings.Split(*models, ",") {
		m = strings.TrimSpace(m)
		for _, gz := range variants {
			var tm openai.Timing
			l, err := openai.New(openai.Config{
				APIKey: key, Model: m, BaseURL: base, AllowCompression: gz,
				Client:   &http.Client{Transport: &http.Transport{Proxy: http.ProxyFromEnvironment, ForceAttemptHTTP2: true}},
				OnTiming: func(t openai.Timing) { tm = t },
			})
			if err != nil {
				_, _ = fmt.Fprintln(os.Stderr, err)
				os.Exit(1)
			}
			name := "identity"
			if gz {
				name = "gzip"
			}
			ctx0, c0 := context.WithTimeout(context.Background(), 10*time.Second)
			_ = l.Warm(ctx0)
			c0()
			var tokens, hdrs []time.Duration
			for i := 0; i < *n; i++ {
				tm = openai.Timing{}
				ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
				r := once(ctx, l, *prompt, &tm)
				cancel()
				if r.err != nil {
					fmt.Printf("%-28s %-8s %5d  error: %v\n", m, name, i, r.err)
				} else {
					var arr []string
					for _, a := range r.arrivals {
						arr = append(arr, fmt.Sprint(a.Milliseconds()))
					}
					fmt.Printf("%-28s %-8s %5d %5s %6s %6s  %s\n", m, name, i, ms(r.timing.Headers), ms(r.timing.FirstToken), ms(r.timing.Total), strings.Join(arr, " "))
					if i > 0 {
						tokens = append(tokens, r.timing.FirstToken)
						hdrs = append(hdrs, r.timing.Headers)
					}
				}
				time.Sleep(*gap)
			}
			fmt.Printf("%-28s %-8s median headers %s ms, first token %s ms\n\n", m, name, strings.TrimSpace(ms(median(hdrs))), strings.TrimSpace(ms(median(tokens))))
		}
	}
}
