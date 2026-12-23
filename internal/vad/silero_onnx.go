//go:build silero_onnx && cgo

package vad

/*
#cgo LDFLAGS: -lonnxruntime
#include <onnxruntime_c_api.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
	const OrtApi* api;
	OrtSessionOptions* opts;
	OrtSession* session;
	OrtMemoryInfo* mem;
} voxflow_silero_ctx;

static OrtEnv* g_voxflow_ort_env = NULL;

static char* voxflow_dup_status(const OrtApi* api, OrtStatus* st) {
	if (!st) return NULL;
	const char* msg = api->GetErrorMessage(st);
	char* out = msg ? strdup(msg) : strdup("unknown onnxruntime error");
	api->ReleaseStatus(st);
	return out;
}

static voxflow_silero_ctx* voxflow_silero_open(const char* model_path, char** err_out) {
	const OrtApiBase* base = OrtGetApiBase();
	if (!base) {
		*err_out = strdup("OrtGetApiBase returned NULL");
		return NULL;
	}
	const OrtApi* api = base->GetApi(ORT_API_VERSION);
	if (!api) {
		*err_out = strdup("GetApi(ORT_API_VERSION) returned NULL");
		return NULL;
	}

	if (!g_voxflow_ort_env) {
		OrtStatus* env_st = api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "voxflow_silero", &g_voxflow_ort_env);
		if (env_st) {
			*err_out = voxflow_dup_status(api, env_st);
			return NULL;
		}
	}

	voxflow_silero_ctx* ctx = (voxflow_silero_ctx*)calloc(1, sizeof(voxflow_silero_ctx));
	if (!ctx) {
		*err_out = strdup("calloc failed");
		return NULL;
	}
	ctx->api = api;

	OrtStatus* st = api->CreateSessionOptions(&ctx->opts);
	if (st) { *err_out = voxflow_dup_status(api, st); goto fail; }

	st = api->SetIntraOpNumThreads(ctx->opts, 1);
	if (st) { *err_out = voxflow_dup_status(api, st); goto fail; }

	st = api->SetInterOpNumThreads(ctx->opts, 1);
	if (st) { *err_out = voxflow_dup_status(api, st); goto fail; }

	st = api->SetSessionGraphOptimizationLevel(ctx->opts, ORT_ENABLE_ALL);
	if (st) { *err_out = voxflow_dup_status(api, st); goto fail; }

	st = api->CreateSession(g_voxflow_ort_env, model_path, ctx->opts, &ctx->session);
	if (st) { *err_out = voxflow_dup_status(api, st); goto fail; }

	st = api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &ctx->mem);
	if (st) { *err_out = voxflow_dup_status(api, st); goto fail; }

	return ctx;

fail:
	if (ctx->mem) api->ReleaseMemoryInfo(ctx->mem);
	if (ctx->session) api->ReleaseSession(ctx->session);
	if (ctx->opts) api->ReleaseSessionOptions(ctx->opts);
	free(ctx);
	return NULL;
}

static char* voxflow_silero_step(
	voxflow_silero_ctx* ctx,
	float* input_576,
	float* state_256,
	float* prob_out
) {
	const OrtApi* api = ctx->api;
	OrtValue* in_tensor = NULL;
	OrtValue* st_tensor = NULL;
	OrtValue* sr_tensor = NULL;
	OrtValue* outputs[2] = {NULL, NULL};
	char* err = NULL;

	int64_t in_shape[2] = {1, 576};
	int64_t st_shape[3] = {2, 1, 128};
	int64_t sr_val = 16000;

	OrtStatus* st = api->CreateTensorWithDataAsOrtValue(
		ctx->mem, input_576, 576 * sizeof(float), in_shape, 2,
		ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in_tensor);
	if (st) { err = voxflow_dup_status(api, st); goto cleanup; }

	st = api->CreateTensorWithDataAsOrtValue(
		ctx->mem, state_256, 256 * sizeof(float), st_shape, 3,
		ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &st_tensor);
	if (st) { err = voxflow_dup_status(api, st); goto cleanup; }

	// Silero VAD v5 expects "sr" as a 0-D int64 scalar tensor.
	st = api->CreateTensorWithDataAsOrtValue(
		ctx->mem, &sr_val, sizeof(int64_t), NULL, 0,
		ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &sr_tensor);
	if (st) { err = voxflow_dup_status(api, st); goto cleanup; }

	const char* input_names[3] = {"input", "state", "sr"};
	const OrtValue* inputs[3] = {in_tensor, st_tensor, sr_tensor};
	const char* output_names[2] = {"output", "stateN"};

	st = api->Run(ctx->session, NULL, input_names, inputs, 3, output_names, 2, outputs);
	if (st) { err = voxflow_dup_status(api, st); goto cleanup; }

	float* out_prob = NULL;
	st = api->GetTensorMutableData(outputs[0], (void**)&out_prob);
	if (st) { err = voxflow_dup_status(api, st); goto cleanup; }
	*prob_out = out_prob[0];

	float* out_state = NULL;
	st = api->GetTensorMutableData(outputs[1], (void**)&out_state);
	if (st) { err = voxflow_dup_status(api, st); goto cleanup; }
	memcpy(state_256, out_state, 256 * sizeof(float));

cleanup:
	if (outputs[1]) api->ReleaseValue(outputs[1]);
	if (outputs[0]) api->ReleaseValue(outputs[0]);
	if (sr_tensor) api->ReleaseValue(sr_tensor);
	if (st_tensor) api->ReleaseValue(st_tensor);
	if (in_tensor) api->ReleaseValue(in_tensor);
	return err;
}
*/
import "C"

import (
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"sync/atomic"
	"time"
	"unsafe"
)

func init() {
	RegisterSileroRunner(newONNXSileroRunner)
}

const (
	maxSileroPoolSize        = 4
	sileroPoolAcquireTimeout = 50 * time.Millisecond
)

// ErrSileroPoolTimeout is returned when all pooled ONNX Runtime sessions stay
// busy past sileroPoolAcquireTimeout, letting SileroModel fall back to energy
// VAD instead of stalling the call's ingest goroutine indefinitely.
var ErrSileroPoolTimeout = errors.New("silero_onnx: session pool acquire timed out")

// onnxSileroPool holds a bounded pool of independent ONNX Runtime sessions for
// a given model path. Each session is checked out exclusively for the duration
// of one RunStep call, enabling parallel VAD inference across concurrent calls
// without sharing a single OrtSession::Run across threads.
type onnxSileroPool struct {
	slots chan *C.voxflow_silero_ctx
}

var (
	sileroCacheMu sync.Mutex
	sileroCache   = map[string]*onnxSileroPool{}
)

// onnxSileroRunner is a lightweight per-call handle to a process-wide cached
// ONNX Runtime session pool (OrtEnv is a process singleton and Silero's LSTM
// state is supplied externally per call, so pooled sessions are safely reused).
type onnxSileroRunner struct {
	pool   *onnxSileroPool
	closed atomic.Bool
}

func sileroPoolSize() int {
	n := runtime.GOMAXPROCS(0)
	if n < 1 {
		return 1
	}
	if n > maxSileroPoolSize {
		return maxSileroPoolSize
	}
	return n
}

func openSileroCtx(key string) (*C.voxflow_silero_ctx, error) {
	cPath := C.CString(key)
	defer C.free(unsafe.Pointer(cPath))

	var cErr *C.char
	ctx := C.voxflow_silero_open(cPath, &cErr)
	if ctx == nil {
		msg := "unknown error"
		if cErr != nil {
			msg = C.GoString(cErr)
			C.free(unsafe.Pointer(cErr))
		}
		return nil, fmt.Errorf("silero_onnx: open session: %s", msg)
	}
	return ctx, nil
}

func newONNXSileroRunner(modelPath string) (SileroRunner, error) {
	if modelPath == "" {
		return nil, errors.New("silero_onnx: VOXFLOW_SILERO_MODEL_PATH is required")
	}
	if _, err := os.Stat(modelPath); err != nil {
		return nil, fmt.Errorf("silero_onnx: model file %q: %w", modelPath, err)
	}
	key := modelPath
	if abs, err := filepath.Abs(modelPath); err == nil {
		key = abs
	}

	sileroCacheMu.Lock()
	defer sileroCacheMu.Unlock()
	if pool, ok := sileroCache[key]; ok {
		return &onnxSileroRunner{pool: pool}, nil
	}

	size := sileroPoolSize()
	slots := make(chan *C.voxflow_silero_ctx, size)
	for i := 0; i < size; i++ {
		ctx, err := openSileroCtx(key)
		if err != nil {
			// If at least one session opened, run with the reduced pool size.
			if i == 0 {
				return nil, err
			}
			break
		}
		slots <- ctx
	}
	pool := &onnxSileroPool{slots: slots}
	sileroCache[key] = pool
	return &onnxSileroRunner{pool: pool}, nil
}

func validateFiniteFloat32(name string, vals []float32) error {
	for i, v := range vals {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return fmt.Errorf("silero_onnx: non-finite %s[%d]=%v", name, i, v)
		}
	}
	return nil
}

func (r *onnxSileroRunner) RunStep(input []float32, state []float32) (float32, error) {
	if len(input) != sileroInputSamples {
		return 0, fmt.Errorf("silero_onnx: input len %d, want %d", len(input), sileroInputSamples)
	}
	if len(state) != sileroStateLen {
		return 0, fmt.Errorf("silero_onnx: state len %d, want %d", len(state), sileroStateLen)
	}
	if err := validateFiniteFloat32("input", input); err != nil {
		return 0, err
	}
	if r.closed.Load() || r.pool == nil {
		return 0, errors.New("silero_onnx: runner closed")
	}

	var ctx *C.voxflow_silero_ctx
	select {
	case ctx = <-r.pool.slots:
	default:
		timer := time.NewTimer(sileroPoolAcquireTimeout)
		select {
		case ctx = <-r.pool.slots:
			timer.Stop()
		case <-timer.C:
			return 0, ErrSileroPoolTimeout
		}
	}
	defer func() { r.pool.slots <- ctx }()

	var prob C.float
	cErr := C.voxflow_silero_step(
		ctx,
		(*C.float)(unsafe.Pointer(&input[0])),
		(*C.float)(unsafe.Pointer(&state[0])),
		&prob,
	)
	if cErr != nil {
		msg := C.GoString(cErr)
		C.free(unsafe.Pointer(cErr))
		return 0, fmt.Errorf("silero_onnx: run step: %s", msg)
	}
	out := float32(prob)
	if math.IsNaN(float64(out)) || math.IsInf(float64(out), 0) {
		return 0, fmt.Errorf("silero_onnx: non-finite output prob: %v", out)
	}
	return out, nil
}

func (r *onnxSileroRunner) Close() error {
	r.closed.Store(true)
	return nil
}
