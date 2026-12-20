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
		Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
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
	hc := &http.Client{
		Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
			return jsonResp(http.StatusOK, `{"ok":true,"detail":"ready","warmup_ms":250,"cpu_cores":4}`), nil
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
	if h.WarmupMs != 250 || h.CPUCores != 4 {
		t.Fatalf("health = %+v", h)
	}
	if got != 1000*time.Millisecond || c.Timeout() != 1000*time.Millisecond {
		t.Fatalf("calibrated timeout = %v, want 1s", got)
	}
}
