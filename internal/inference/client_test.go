package inference

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/sayhi-captain/voxflow/internal/provider"
	"github.com/sayhi-captain/voxflow/internal/state"
)

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func jsonResp(status int, body string) *http.Response {
	return &http.Response{
		StatusCode: status,
		Header:     make(http.Header),
		Body:       io.NopCloser(strings.NewReader(body)),
	}
}

func TestClientPredictTurnSuccessAndPayload(t *testing.T) {
	var gotReq wireTurnRequest
	var gotPCMBytes int
	hc := &http.Client{
		Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
			if r.URL.Path != "/v1/predict_turn_bin" {
				t.Errorf("path = %s, want /v1/predict_turn_bin", r.URL.Path)
			}
			raw, err := io.ReadAll(r.Body)
			if err != nil || len(raw) < 4 {
				return jsonResp(http.StatusBadRequest, `{"error":"short body"}`), nil
			}
			hdrLen := int(binary.BigEndian.Uint32(raw[:4]))
			if err := json.Unmarshal(raw[4:4+hdrLen], &gotReq); err != nil {
				return jsonResp(http.StatusBadRequest, `{"error":"bad header"}`), nil
			}
			gotPCMBytes = len(raw) - 4 - hdrLen
			return jsonResp(http.StatusOK, `{"eou_prob":0.87,"audio_prob":0.82,"text_prob":0.91,"model_version":"smart-turn-v1","infer_ms":18,"queue_ms":2,"batch_size":1}`), nil
		}),
	}

	c, err := NewClient(Config{
		Address:    "/run/voice/infer.sock",
		Timeout:    200 * time.Millisecond,
		Model:      "smart-turn",
		HTTPClient: hc,
	})
	if err != nil {
		t.Fatal(err)
	}

	ch := make(chan provider.TurnResult, 1)
	err = c.PredictTurn(context.Background(), provider.TurnRequest{
		Tags:          state.Tags{Session: 7, TurnID: 3},
		PCM16:         []int16{100, -200, 300},
		AgentText:     "请问您需要什么帮助？",
		UserText:      "我查一下订单",
		Language:      "zh-CN",
		ASRConfidence: 0.94,
	}, func(res provider.TurnResult) {
		ch <- res
	})
	if err != nil {
		t.Fatal(err)
	}

	res := <-ch
	if res.Err != nil {
		t.Fatalf("unexpected err: %v", res.Err)
	}
	if res.EOUProb != 0.87 || res.ModelVersion != "smart-turn-v1" || res.InferMs != 18 || res.QueueMs != 2 {
		t.Fatalf("res = %+v", res)
	}
	if gotReq.Ctx.SessionID != "7" || gotReq.Ctx.TurnID != 3 || gotPCMBytes != 6 || gotReq.UserText != "我查一下订单" || gotReq.ASRConfidence != 0.94 {
		t.Fatalf("gotReq = %+v gotPCMBytes=%d", gotReq, gotPCMBytes)
	}
}

func TestClientPredictTurnBinaryFallbackToJSON(t *testing.T) {
	var gotJSON wireTurnRequest
	hc := &http.Client{
		Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
			if r.URL.Path == "/v1/predict_turn_bin" {
				return jsonResp(http.StatusNotFound, `{"error":"not found"}`), nil
			}
			if err := json.NewDecoder(r.Body).Decode(&gotJSON); err != nil {
				return jsonResp(http.StatusBadRequest, `{"error":"bad json"}`), nil
			}
			return jsonResp(http.StatusOK, `{"eou_prob":0.75}`), nil
		}),
	}
	c, err := NewClient(Config{Address: "127.0.0.1:9000", Timeout: 200 * time.Millisecond, HTTPClient: hc})
	if err != nil {
		t.Fatal(err)
	}
	res := c.PredictTurnSync(context.Background(), provider.TurnRequest{
		Tags:     state.Tags{Session: 1, TurnID: 2},
		PCM16:    []int16{1, 2},
		UserText: "hello",
	})
	if res.Err != nil || res.EOUProb != 0.75 || gotJSON.PCM16B64 == "" {
		t.Fatalf("fallback failed: res=%+v gotJSON=%+v", res, gotJSON)
	}
}

func TestClientPredictTurnTimeoutDegradesGracefully(t *testing.T) {
	hc := &http.Client{
		Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
			<-r.Context().Done()
			return nil, r.Context().Err()
		}),
	}
	c, err := NewClient(Config{
		Address:    "127.0.0.1:9000",
		Timeout:    25 * time.Millisecond,
		HTTPClient: hc,
	})
	if err != nil {
		t.Fatal(err)
	}
	res := c.PredictTurnSync(context.Background(), provider.TurnRequest{Tags: state.Tags{Session: 1, TurnID: 1}})
	if !errors.Is(res.Err, context.DeadlineExceeded) {
		t.Fatalf("err = %v, want DeadlineExceeded", res.Err)
	}
}

func TestClientHealthAndListModels(t *testing.T) {
	hc := &http.Client{
		Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
			switch r.URL.Path {
			case "/healthz":
				return jsonResp(http.StatusOK, `{"ok":true,"detail":"ready"}`), nil
			case "/v1/list_models":
				return jsonResp(http.StatusOK, `{"models":[{"name":"smart-turn","version":"v1","languages":["zh","en"]}]}`), nil
			default:
				return jsonResp(http.StatusNotFound, "not found"), nil
			}
		}),
	}
	c, err := NewClient(Config{Address: "/run/voice/infer.sock", HTTPClient: hc})
	if err != nil {
		t.Fatal(err)
	}
	h, err := c.Health(context.Background())
	if err != nil || !h.OK {
		t.Fatalf("health = %+v err=%v", h, err)
	}
	ms, err := c.ListModels(context.Background())
	if err != nil || len(ms) != 1 || ms[0].Name != "smart-turn" {
		t.Fatalf("models = %+v err=%v", ms, err)
	}
}

func TestClientPredictTurnDropsResultWhenContextCancelled(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	hc := &http.Client{
		Transport: roundTripFunc(func(_ *http.Request) (*http.Response, error) {
			cancel()
			return jsonResp(http.StatusOK, `{"eou_prob":0.95,"model_version":"v1","infer_ms":5}`), nil
		}),
	}
	c, err := NewClient(Config{Address: "/run/voice/infer.sock", HTTPClient: hc})
	if err != nil {
		t.Fatal(err)
	}
	called := make(chan struct{}, 1)
	if err := c.PredictTurn(ctx, provider.TurnRequest{Tags: state.Tags{Session: 1, TurnID: 1}}, func(provider.TurnResult) {
		called <- struct{}{}
	}); err != nil {
		t.Fatal(err)
	}
	select {
	case <-called:
		t.Fatal("sink must not be invoked after context cancellation")
	case <-time.After(30 * time.Millisecond):
	}
}

func TestClientCalibrateTimeout(t *testing.T) {
	cases := []struct {
		name     string
		body     string
		want     time.Duration
		wantWarm uint32
	}{
		{"clamped_low", `{"ok":true,"detail":"ready","warmup_ms":50,"cpu_cores":8}`, 650 * time.Millisecond, 50},
		{"scaled_mid", `{"ok":true,"detail":"ready","warmup_ms":250,"cpu_cores":4}`, 1000 * time.Millisecond, 250},
		{"clamped_high", `{"ok":true,"detail":"ready","warmup_ms":900,"cpu_cores":1}`, 1500 * time.Millisecond, 900},
		{"not_ok_keeps_default", `{"ok":false,"detail":"warming","warmup_ms":250}`, DefaultTimeout, 250},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			hc := &http.Client{
				Transport: roundTripFunc(func(_ *http.Request) (*http.Response, error) {
					return jsonResp(http.StatusOK, tc.body), nil
				}),
			}
			c, err := NewClient(Config{Address: "/run/voice/infer.sock", HTTPClient: hc})
			if err != nil {
				t.Fatal(err)
			}
			got, h, err := c.CalibrateTimeout(context.Background())
			if err != nil {
				t.Fatalf("CalibrateTimeout err = %v", err)
			}
			if h.WarmupMs != tc.wantWarm {
				t.Fatalf("warmup_ms = %d, want %d", h.WarmupMs, tc.wantWarm)
			}
			if got != tc.want || c.Timeout() != tc.want {
				t.Fatalf("timeout = %v, want %v", got, tc.want)
			}
		})
	}
}

func TestClientBackchannelAndErrorHandling(t *testing.T) {
	t.Run("backchannel_success", func(t *testing.T) {
		var got wireBackchannelRequest
		hc := &http.Client{
			Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
				if r.URL.Path != "/v1/classify_backchannel" {
					t.Errorf("path = %s", r.URL.Path)
				}
				if err := json.NewDecoder(r.Body).Decode(&got); err != nil {
					return jsonResp(http.StatusBadRequest, "bad json"), nil
				}
				return jsonResp(http.StatusOK, `{"is_backchannel":true,"confidence":0.92,"intent_label":"backchannel","model_version":"bc-v1","infer_ms":12}`), nil
			}),
		}
		c, err := NewClient(Config{Address: "127.0.0.1:9000", HTTPClient: hc})
		if err != nil {
			t.Fatal(err)
		}
		ch := make(chan provider.BackchannelResult, 1)
		if err := c.ClassifyBackchannel(context.Background(), provider.BackchannelRequest{
			Tags:             state.Tags{Session: 2, TurnID: 5, GenID: 9},
			Text:             "uh huh",
			SpeechMs:         240,
			AcousticFeatures: []float32{-18.5, -10.2},
			Language:         "en-US",
		}, func(res provider.BackchannelResult) { ch <- res }); err != nil {
			t.Fatal(err)
		}
		res := <-ch
		if res.Err != nil || !res.IsBackchannel || res.Confidence != 0.92 || res.IntentLabel != "backchannel" {
			t.Fatalf("res = %+v", res)
		}
		if got.Text != "uh huh" || got.SpeechMs != 240 || len(got.AcousticFeatures) != 2 {
			t.Fatalf("got = %+v", got)
		}
	})

	t.Run("worker_and_http_errors", func(t *testing.T) {
		hc := &http.Client{
			Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
				switch r.URL.Path {
				case "/v1/predict_turn":
					return jsonResp(http.StatusOK, `{"error":"model not loaded"}`), nil
				case "/v1/classify_backchannel":
					return jsonResp(http.StatusServiceUnavailable, "overloaded"), nil
				default:
					return jsonResp(http.StatusInternalServerError, "boom"), nil
				}
			}),
		}
		c, err := NewClient(Config{Address: "127.0.0.1:9000", HTTPClient: hc})
		if err != nil {
			t.Fatal(err)
		}
		tr := c.PredictTurnSync(context.Background(), provider.TurnRequest{
			HasCachedAudioProb: true,
			CachedAudioProb:    0.7,
			UserText:           "hello",
		})
		if tr.Err == nil || !strings.Contains(tr.Err.Error(), "model not loaded") {
			t.Fatalf("expected worker error, got %+v", tr)
		}
		br := c.ClassifyBackchannelSync(context.Background(), provider.BackchannelRequest{Text: "wait"})
		if br.Err == nil || !strings.Contains(br.Err.Error(), "status 503") {
			t.Fatalf("expected 503 error, got %+v", br)
		}
	})

	t.Run("validation_errors", func(t *testing.T) {
		if _, err := NewClient(Config{Address: ""}); err == nil {
			t.Fatal("expected error for empty address")
		}
		c, err := NewClient(Config{Address: "/tmp/test.sock"})
		if err != nil {
			t.Fatal(err)
		}
		if err := c.PredictTurn(context.Background(), provider.TurnRequest{}, nil); err == nil {
			t.Fatal("expected error for nil PredictTurn sink")
		}
		if err := c.ClassifyBackchannel(context.Background(), provider.BackchannelRequest{}, nil); err == nil {
			t.Fatal("expected error for nil ClassifyBackchannel sink")
		}
	})
}

func TestClientDedicatedBackchannelTransportAndPoolSizing(t *testing.T) {
	var eouHost, bcHost string
	eouHC := &http.Client{
		Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
			eouHost = r.URL.Host
			return jsonResp(http.StatusOK, `{"eou_prob":0.81,"audio_prob":0.81,"text_prob":0.0}`), nil
		}),
	}
	bcHC := &http.Client{
		Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
			bcHost = r.URL.Host
			return jsonResp(http.StatusOK, `{"is_backchannel":true,"confidence":0.95,"intent_label":"backchannel"}`), nil
		}),
	}
	c, err := NewClient(Config{
		Address:      "127.0.0.1:9001",
		BCAddress:    "127.0.0.1:9002",
		HTTPClient:   eouHC,
		BCHTTPClient: bcHC,
	})
	if err != nil {
		t.Fatal(err)
	}
	tr := c.PredictTurnSync(context.Background(), provider.TurnRequest{HasCachedAudioProb: true, CachedAudioProb: 0.81})
	if tr.Err != nil || eouHost != "127.0.0.1:9001" {
		t.Fatalf("unexpected EOU routing: res=%+v host=%q", tr, eouHost)
	}
	br := c.ClassifyBackchannelSync(context.Background(), provider.BackchannelRequest{Text: "mmhmm"})
	if br.Err != nil || !br.IsBackchannel || bcHost != "127.0.0.1:9002" {
		t.Fatalf("unexpected BC routing: res=%+v host=%q", br, bcHost)
	}

	// Default construction allocates separate transports sized to MaxIdleConns.
	c2, err := NewClient(Config{Address: "127.0.0.1:9001", MaxIdleConns: 256})
	if err != nil {
		t.Fatal(err)
	}
	if c2.http == c2.bcHTTP {
		t.Fatal("expected dedicated HTTP clients for EOU and backchannel")
	}
	trp, ok := c2.http.Transport.(*http.Transport)
	if !ok || trp.MaxIdleConns != 256 || trp.MaxIdleConnsPerHost != 256 {
		t.Fatalf("unexpected EOU transport pool config: %+v", c2.http.Transport)
	}
	bcTrp, ok := c2.bcHTTP.Transport.(*http.Transport)
	if !ok || bcTrp.MaxIdleConns != 256 || bcTrp.MaxIdleConnsPerHost != 256 {
		t.Fatalf("unexpected BC transport pool config: %+v", c2.bcHTTP.Transport)
	}
}
