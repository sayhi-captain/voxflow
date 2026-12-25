// Package inference implements the Go client for the out-of-process inference
// worker (served over unix:///run/voice/infer.sock or TCP).
//
// It uses HTTP/1.1 + JSON over a Unix domain socket (or TCP host:port) with
// zero third-party Go dependencies, mirroring the PredictTurn / ListModels /
// Health RPC contract field-for-field and enforcing per-request deadlines so
// worker stalls degrade cleanly to the fallback endpointing window.
package inference

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"strings"
	"sync/atomic"
	"time"

	"github.com/sayhi-captain/voxflow/internal/provider"
)

const (
	// DefaultSocketPath is the canonical UDS path from design v2 section 6.2.
	DefaultSocketPath = "/run/voice/infer.sock"
	// DefaultTimeout is the per-request PredictTurn deadline budget when
	// auto-calibration is unavailable.
	DefaultTimeout = 500 * time.Millisecond
	// DefaultBackchannelTimeout is the per-request ClassifyBackchannel deadline budget.
	DefaultBackchannelTimeout = 80 * time.Millisecond
	// DefaultMaxIdleConns sizes per-transport keep-alive pools for high-concurrency bursts.
	DefaultMaxIdleConns = 128
)

// Config configures a Client.
type Config struct {
	// Address is a Unix socket path ("/run/voice/infer.sock" or
	// "unix:///run/voice/infer.sock") or a TCP host:port ("127.0.0.1:9000").
	Address string
	// BCAddress optionally routes ClassifyBackchannel RPCs to an isolated
	// listener/deployment so EOU queueing cannot starve backchannel latency.
	BCAddress    string
	Timeout      time.Duration
	MaxIdleConns int
	Model        string
	ModelVersion string
	ExperimentID string
	// HTTPClient optionally overrides the underlying HTTP client (tests).
	HTTPClient *http.Client
	// BCHTTPClient optionally overrides the backchannel HTTP client (tests).
	BCHTTPClient *http.Client
}

// Client talks to the inference worker and implements provider.TurnPredictor.
type Client struct {
	scheme       string
	host         string
	bcScheme     string
	bcHost       string
	timeoutNs    atomic.Int64
	model        string
	modelVersion string
	experimentID string
	http         *http.Client
	bcHTTP       *http.Client
}

var (
	_ provider.TurnPredictor         = (*Client)(nil)
	_ provider.BackchannelClassifier = (*Client)(nil)
)

func buildHTTPTransportClient(addr string, timeout time.Duration, maxIdle int, override *http.Client) (string, string, *http.Client, error) {
	scheme := "http"
	host := "localhost"
	hc := override

	if strings.HasPrefix(addr, "http://") || strings.HasPrefix(addr, "https://") {
		u, err := url.Parse(addr)
		if err != nil || u.Host == "" {
			return "", "", nil, fmt.Errorf("inference: invalid address %q", addr)
		}
		scheme = u.Scheme
		host = u.Host
		if hc == nil {
			hc = &http.Client{
				Transport: &http.Transport{
					MaxIdleConns:        maxIdle,
					MaxIdleConnsPerHost: maxIdle,
					IdleConnTimeout:     60 * time.Second,
				},
			}
		}
		return scheme, host, hc, nil
	}
	if !strings.HasPrefix(addr, "/") && !strings.HasPrefix(addr, "unix://") && strings.Contains(addr, ":") {
		host = addr
		if hc == nil {
			hc = &http.Client{
				Transport: &http.Transport{
					MaxIdleConns:        maxIdle,
					MaxIdleConnsPerHost: maxIdle,
					IdleConnTimeout:     60 * time.Second,
				},
			}
		}
		return scheme, host, hc, nil
	}
	sockPath := strings.TrimPrefix(addr, "unix://")
	if hc == nil {
		dialer := &net.Dialer{Timeout: timeout}
		hc = &http.Client{
			Transport: &http.Transport{
				DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
					return dialer.DialContext(ctx, "unix", sockPath)
				},
				MaxIdleConns:        maxIdle,
				MaxIdleConnsPerHost: maxIdle,
				IdleConnTimeout:     60 * time.Second,
			},
		}
	}
	return scheme, host, hc, nil
}

// NewClient constructs a Client for a Unix socket path or TCP address.
func NewClient(cfg Config) (*Client, error) {
	addr := strings.TrimSpace(cfg.Address)
	if addr == "" {
		return nil, errors.New("inference: address is required")
	}
	timeout := cfg.Timeout
	if timeout <= 0 {
		timeout = DefaultTimeout
	}
	maxIdle := cfg.MaxIdleConns
	if maxIdle <= 0 {
		maxIdle = DefaultMaxIdleConns
	}

	scheme, host, hc, err := buildHTTPTransportClient(addr, timeout, maxIdle, cfg.HTTPClient)
	if err != nil {
		return nil, err
	}

	bcAddr := strings.TrimSpace(cfg.BCAddress)
	bcOverride := cfg.BCHTTPClient
	if bcAddr == "" {
		bcAddr = addr
		if bcOverride == nil && cfg.HTTPClient != nil {
			bcOverride = hc
		}
	}
	bcScheme, bcHost, bcHC, err := buildHTTPTransportClient(bcAddr, timeout, maxIdle, bcOverride)
	if err != nil {
		return nil, err
	}

	c := &Client{
		scheme:       scheme,
		host:         host,
		bcScheme:     bcScheme,
		bcHost:       bcHost,
		model:        cfg.Model,
		modelVersion: cfg.ModelVersion,
		experimentID: cfg.ExperimentID,
		http:         hc,
		bcHTTP:       bcHC,
	}
	c.timeoutNs.Store(int64(timeout))
	return c, nil
}

func (c *Client) endpoint(path string) string {
	return (&url.URL{Scheme: c.scheme, Host: c.host, Path: path}).String()
}

func (c *Client) bcEndpoint(path string) string {
	return (&url.URL{Scheme: c.bcScheme, Host: c.bcHost, Path: path}).String()
}

type wireCtx struct {
	SessionID    string `json:"session_id"`
	TurnID       uint64 `json:"turn_id"`
	GenID        uint64 `json:"gen_id"`
	DeadlineMs   uint32 `json:"deadline_ms"`
	Model        string `json:"model,omitempty"`
	ModelVersion string `json:"model_version,omitempty"`
	ExperimentID string `json:"experiment_id,omitempty"`
}

type wireTurnRequest struct {
	Ctx             wireCtx  `json:"ctx"`
	PCM16B64        string   `json:"pcm16_16k,omitempty"`
	AgentText       string   `json:"agent_text,omitempty"`
	UserText        string   `json:"user_text,omitempty"`
	Language        string   `json:"language,omitempty"`
	ASRConfidence   float64  `json:"asr_confidence,omitempty"`
	TextUnfinalized bool     `json:"text_unfinalized,omitempty"`
	CachedAudioProb *float64 `json:"cached_audio_prob,omitempty"`
}

type wireTurnResponse struct {
	EOUProb      float64 `json:"eou_prob"`
	AudioProb    float64 `json:"audio_prob"`
	TextProb     float64 `json:"text_prob"`
	ModelVersion string  `json:"model_version"`
	InferMs      uint32  `json:"infer_ms"`
	AudioInferMs uint32  `json:"audio_infer_ms,omitempty"`
	TextInferMs  uint32  `json:"text_infer_ms,omitempty"`
	QueueMs      uint32  `json:"queue_ms"`
	BatchSize    uint32  `json:"batch_size"`
	Error        string  `json:"error,omitempty"`
}

type wireBackchannelRequest struct {
	Ctx              wireCtx   `json:"ctx"`
	Text             string    `json:"text,omitempty"`
	AgentText        string    `json:"agent_text,omitempty"`
	SpeechMs         uint32    `json:"speech_ms"`
	AcousticFeatures []float32 `json:"acoustic_features,omitempty"`
	Language         string    `json:"language,omitempty"`
}

type wireBackchannelResponse struct {
	IsBackchannel bool    `json:"is_backchannel"`
	Confidence    float64 `json:"confidence"`
	IntentLabel   string  `json:"intent_label"`
	ModelVersion  string  `json:"model_version"`
	InferMs       uint32  `json:"infer_ms"`
	Error         string  `json:"error,omitempty"`
}

// ModelInfo mirrors voice.infer.v1.ModelInfo.
type ModelInfo struct {
	Name        string   `json:"name"`
	Version     string   `json:"version"`
	SHA256      string   `json:"sha256"`
	LicenseNote string   `json:"license_note"`
	Languages   []string `json:"languages"`
}

// HealthStatus mirrors voice.infer.v1.HealthResponse.
type HealthStatus struct {
	OK       bool   `json:"ok"`
	Detail   string `json:"detail"`
	WarmupMs uint32 `json:"warmup_ms,omitempty"`
	CPUCores int    `json:"cpu_cores,omitempty"`
}

// Timeout returns the active PredictTurn deadline budget.
func (c *Client) Timeout() time.Duration { return time.Duration(c.timeoutNs.Load()) }

// CalibrateTimeout queries GET /healthz on the worker and adapts the client's
// PredictTurn deadline budget from the measured startup warmup latency
// (clamped to [650ms, 1500ms]). Safe for concurrent calls.
func (c *Client) CalibrateTimeout(ctx context.Context) (time.Duration, HealthStatus, error) {
	probeCtx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(probeCtx, http.MethodGet, c.endpoint("/healthz"), nil)
	if err != nil {
		return c.Timeout(), HealthStatus{}, err
	}
	resp, err := c.http.Do(req)
	if err != nil {
		return c.Timeout(), HealthStatus{}, err
	}
	defer func() { _ = resp.Body.Close() }()
	var h HealthStatus
	if err := json.NewDecoder(io.LimitReader(resp.Body, 64<<10)).Decode(&h); err != nil {
		return c.Timeout(), HealthStatus{}, err
	}
	if h.OK && h.WarmupMs > 0 {
		auto := time.Duration(h.WarmupMs) * 4 * time.Millisecond
		if auto < 650*time.Millisecond {
			auto = 650 * time.Millisecond
		}
		if auto > 1500*time.Millisecond {
			auto = 1500 * time.Millisecond
		}
		c.timeoutNs.Store(int64(auto))
	}
	return c.Timeout(), h, nil
}

// PredictTurn dispatches an asynchronous PredictTurn RPC to the worker and
// invokes sink with the result (or error on timeout/disconnect).
func (c *Client) PredictTurn(ctx context.Context, req provider.TurnRequest, sink func(provider.TurnResult)) error {
	if sink == nil {
		return errors.New("inference: nil sink")
	}
	var pcmCopy []int16
	if len(req.PCM16) > 0 {
		pcmCopy = append([]int16(nil), req.PCM16...)
	}
	reqCopy := req
	reqCopy.PCM16 = pcmCopy

	go func() {
		res := c.PredictTurnSync(ctx, reqCopy)
		if ctx.Err() != nil {
			// Caller cancelled (e.g. user resumed speaking): drop silently.
			return
		}
		sink(res)
	}()
	return nil
}

// PredictTurnSync executes one PredictTurn RPC synchronously with deadline enforcement.
func (c *Client) PredictTurnSync(ctx context.Context, req provider.TurnRequest) provider.TurnResult {
	deadline := c.Timeout()
	if req.DeadlineMs > 0 {
		deadline = time.Duration(req.DeadlineMs) * time.Millisecond
	}
	rctx, cancel := context.WithTimeout(ctx, deadline)
	defer cancel()

	wreq := wireTurnRequest{
		Ctx: wireCtx{
			SessionID:    fmt.Sprintf("%d", req.Tags.Session),
			TurnID:       req.Tags.TurnID,
			GenID:        req.Tags.GenID,
			DeadlineMs:   uint32(deadline.Milliseconds()),
			Model:        c.model,
			ModelVersion: c.modelVersion,
			ExperimentID: c.experimentID,
		},
		AgentText:       req.AgentText,
		UserText:        req.UserText,
		Language:        req.Language,
		ASRConfidence:   req.ASRConfidence,
		TextUnfinalized: req.TextUnfinalized,
	}
	useBinary := !req.HasCachedAudioProb && len(req.PCM16) > 0
	var resp *http.Response
	if useBinary {
		hdr, err := json.Marshal(wreq)
		if err != nil {
			return provider.TurnResult{Err: fmt.Errorf("inference: marshal request: %w", err)}
		}
		frame := encodeBinaryTurnFrame(hdr, req.PCM16)
		httpReq, err := http.NewRequestWithContext(rctx, http.MethodPost, c.endpoint("/v1/predict_turn_bin"), bytes.NewReader(frame))
		if err != nil {
			return provider.TurnResult{Err: fmt.Errorf("inference: build binary request: %w", err)}
		}
		httpReq.Header.Set("Content-Type", "application/octet-stream")
		resp, err = c.http.Do(httpReq)
		if err != nil {
			return provider.TurnResult{Err: fmt.Errorf("inference: predict_turn_bin rpc: %w", err)}
		}
		if resp.StatusCode == http.StatusNotFound {
			_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
			_ = resp.Body.Close()
			resp = nil
		}
	}
	if resp == nil {
		if req.HasCachedAudioProb {
			p := req.CachedAudioProb
			wreq.CachedAudioProb = &p
		} else {
			wreq.PCM16B64 = encodePCM16Base64(req.PCM16)
		}
		body, err := json.Marshal(wreq)
		if err != nil {
			return provider.TurnResult{Err: fmt.Errorf("inference: marshal request: %w", err)}
		}
		httpReq, err := http.NewRequestWithContext(rctx, http.MethodPost, c.endpoint("/v1/predict_turn"), bytes.NewReader(body))
		if err != nil {
			return provider.TurnResult{Err: fmt.Errorf("inference: build request: %w", err)}
		}
		httpReq.Header.Set("Content-Type", "application/json")

		resp, err = c.http.Do(httpReq)
		if err != nil {
			return provider.TurnResult{Err: fmt.Errorf("inference: predict_turn rpc: %w", err)}
		}
	}
	defer func() { _ = resp.Body.Close() }()

	raw, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		return provider.TurnResult{Err: fmt.Errorf("inference: read response: %w", err)}
	}
	if resp.StatusCode != http.StatusOK {
		return provider.TurnResult{Err: fmt.Errorf("inference: status %d: %s", resp.StatusCode, strings.TrimSpace(string(raw)))}
	}
	var wres wireTurnResponse
	if err := json.Unmarshal(raw, &wres); err != nil {
		return provider.TurnResult{Err: fmt.Errorf("inference: decode response: %w", err)}
	}
	if wres.Error != "" {
		return provider.TurnResult{Err: fmt.Errorf("inference: worker error: %s", wres.Error)}
	}
	return provider.TurnResult{
		EOUProb:      wres.EOUProb,
		AudioProb:    wres.AudioProb,
		TextProb:     wres.TextProb,
		ModelVersion: wres.ModelVersion,
		InferMs:      wres.InferMs,
		AudioInferMs: wres.AudioInferMs,
		TextInferMs:  wres.TextInferMs,
		QueueMs:      wres.QueueMs,
	}
}

// ClassifyBackchannel dispatches an asynchronous ClassifyBackchannel RPC to
// the worker and invokes sink with the result.
func (c *Client) ClassifyBackchannel(ctx context.Context, req provider.BackchannelRequest, sink func(provider.BackchannelResult)) error {
	if sink == nil {
		return errors.New("inference: nil sink")
	}
	reqCopy := req
	if len(req.AcousticFeatures) > 0 {
		reqCopy.AcousticFeatures = append([]float32(nil), req.AcousticFeatures...)
	}
	go func() {
		res := c.ClassifyBackchannelSync(ctx, reqCopy)
		if ctx.Err() != nil {
			return
		}
		sink(res)
	}()
	return nil
}

// ClassifyBackchannelSync executes one ClassifyBackchannel RPC synchronously
// with deadline enforcement (default 80 ms).
func (c *Client) ClassifyBackchannelSync(ctx context.Context, req provider.BackchannelRequest) provider.BackchannelResult {
	deadline := DefaultBackchannelTimeout
	if t := c.Timeout(); t > 0 && t < deadline {
		deadline = t
	}
	if req.DeadlineMs > 0 {
		deadline = time.Duration(req.DeadlineMs) * time.Millisecond
	}
	rctx, cancel := context.WithTimeout(ctx, deadline)
	defer cancel()

	wreq := wireBackchannelRequest{
		Ctx: wireCtx{
			SessionID:    fmt.Sprintf("%d", req.Tags.Session),
			TurnID:       req.Tags.TurnID,
			GenID:        req.Tags.GenID,
			DeadlineMs:   uint32(deadline.Milliseconds()),
			Model:        c.model,
			ModelVersion: c.modelVersion,
			ExperimentID: c.experimentID,
		},
		Text:             req.Text,
		AgentText:        req.AgentText,
		SpeechMs:         req.SpeechMs,
		AcousticFeatures: req.AcousticFeatures,
		Language:         req.Language,
	}
	body, err := json.Marshal(wreq)
	if err != nil {
		return provider.BackchannelResult{Err: fmt.Errorf("inference: marshal backchannel request: %w", err)}
	}
	httpReq, err := http.NewRequestWithContext(rctx, http.MethodPost, c.bcEndpoint("/v1/classify_backchannel"), bytes.NewReader(body))
	if err != nil {
		return provider.BackchannelResult{Err: fmt.Errorf("inference: build backchannel request: %w", err)}
	}
	httpReq.Header.Set("Content-Type", "application/json")

	resp, err := c.bcHTTP.Do(httpReq)
	if err != nil {
		return provider.BackchannelResult{Err: fmt.Errorf("inference: classify_backchannel rpc: %w", err)}
	}
	defer func() { _ = resp.Body.Close() }()

	raw, err := io.ReadAll(io.LimitReader(resp.Body, 256<<10))
	if err != nil {
		return provider.BackchannelResult{Err: fmt.Errorf("inference: read backchannel response: %w", err)}
	}
	if resp.StatusCode != http.StatusOK {
		return provider.BackchannelResult{Err: fmt.Errorf("inference: status %d: %s", resp.StatusCode, strings.TrimSpace(string(raw)))}
	}
	var wres wireBackchannelResponse
	if err := json.Unmarshal(raw, &wres); err != nil {
		return provider.BackchannelResult{Err: fmt.Errorf("inference: decode backchannel response: %w", err)}
	}
	if wres.Error != "" {
		return provider.BackchannelResult{Err: fmt.Errorf("inference: worker error: %s", wres.Error)}
	}
	return provider.BackchannelResult{
		IsBackchannel: wres.IsBackchannel,
		Confidence:    wres.Confidence,
		IntentLabel:   wres.IntentLabel,
		ModelVersion:  wres.ModelVersion,
		InferMs:       wres.InferMs,
	}
}

// Health calls GET /healthz on the worker.
func (c *Client) Health(ctx context.Context) (HealthStatus, error) {
	rctx, cancel := context.WithTimeout(ctx, c.Timeout())
	defer cancel()
	req, err := http.NewRequestWithContext(rctx, http.MethodGet, c.endpoint("/healthz"), nil)
	if err != nil {
		return HealthStatus{}, err
	}
	resp, err := c.http.Do(req)
	if err != nil {
		return HealthStatus{}, err
	}
	defer func() { _ = resp.Body.Close() }()
	var h HealthStatus
	if err := json.NewDecoder(io.LimitReader(resp.Body, 64<<10)).Decode(&h); err != nil {
		return HealthStatus{}, err
	}
	return h, nil
}

// ListModels calls GET /v1/list_models on the worker.
func (c *Client) ListModels(ctx context.Context) ([]ModelInfo, error) {
	rctx, cancel := context.WithTimeout(ctx, c.Timeout())
	defer cancel()
	req, err := http.NewRequestWithContext(rctx, http.MethodGet, c.endpoint("/v1/list_models"), nil)
	if err != nil {
		return nil, err
	}
	resp, err := c.http.Do(req)
	if err != nil {
		return nil, err
	}
	defer func() { _ = resp.Body.Close() }()
	var out struct {
		Models []ModelInfo `json:"models"`
	}
	if err := json.NewDecoder(io.LimitReader(resp.Body, 256<<10)).Decode(&out); err != nil {
		return nil, err
	}
	return out.Models, nil
}

func encodeBinaryTurnFrame(headerJSON []byte, pcm []int16) []byte {
	frame := make([]byte, 4+len(headerJSON)+len(pcm)*2)
	binary.BigEndian.PutUint32(frame[:4], uint32(len(headerJSON)))
	copy(frame[4:], headerJSON)
	off := 4 + len(headerJSON)
	for i, s := range pcm {
		binary.LittleEndian.PutUint16(frame[off+2*i:], uint16(s))
	}
	return frame
}

func encodePCM16Base64(pcm []int16) string {
	if len(pcm) == 0 {
		return ""
	}
	raw := make([]byte, len(pcm)*2)
	for i, s := range pcm {
		binary.LittleEndian.PutUint16(raw[2*i:], uint16(s))
	}
	return base64.StdEncoding.EncodeToString(raw)
}
