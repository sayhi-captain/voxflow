package replay

import (
	"io"
	"math"
	"math/rand"
	"net/http"
	"reflect"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/sayhi-captain/voxflow/eval/dataset"
	"github.com/sayhi-captain/voxflow/internal/arbiter"
	"github.com/sayhi-captain/voxflow/internal/audio"
	"github.com/sayhi-captain/voxflow/internal/clock"
	"github.com/sayhi-captain/voxflow/internal/experiment"
	"github.com/sayhi-captain/voxflow/internal/inference"
	"github.com/sayhi-captain/voxflow/internal/provider"
	"github.com/sayhi-captain/voxflow/internal/telemetry"
	"github.com/sayhi-captain/voxflow/internal/vad"
)

// buildAudio makes speech/silence segments (ms) at -20 dBFS / -66 dBFS.
func buildAudio(segs ...[2]int) []int16 {
	rng := rand.New(rand.NewSource(1))
	var pcm []int16
	n := 0
	for _, s := range segs {
		for i := 0; i < s[0]*16; i++ {
			v := 0.0005 * rng.NormFloat64()
			if s[1] == 1 {
				v += 0.1 * math.Sin(2*math.Pi*180*float64(n)/audio.SampleRate)
			}
			pcm = append(pcm, int16(v*32767))
			n++
		}
	}
	return pcm
}

func find(evs []telemetry.Event, typ telemetry.EventType) []telemetry.Event {
	var out []telemetry.Event
	for _, e := range evs {
		if e.Type == typ {
			out = append(out, e)
		}
	}
	return out
}

func TestFixed500IsPrematureOnLongPauseOnly(t *testing.T) {
	cfg := experiment.Default()
	// speech 1 s | pause 900 ms | speech 1 s | tail; speech starts at 400 ms.
	pcm := buildAudio([2]int{400, 0}, [2]int{1000, 1}, [2]int{900, 0}, [2]int{1000, 1})
	pauseStart, pauseEnd := 1400.0, 2300.0

	res, err := Run(cfg, pcm, Options{})
	if err != nil {
		t.Fatal(err)
	}
	if res.Discontinuities != 0 {
		t.Fatalf("discontinuities = %d", res.Discontinuities)
	}
	audioEv := find(res.Events, telemetry.TTSFirstAudio)
	if len(audioEv) == 0 {
		t.Fatal("no agent audio at all")
	}
	first := clock.SamplesToMs(audioEv[0].TsSamples)
	if !(first >= pauseStart && first < pauseEnd) {
		t.Fatalf("first audio at %.1f ms, want inside the pause [%v,%v) for a 500 ms policy", first, pauseStart, pauseEnd)
	}

	// Same audio with a 1200 ms window: the agent must wait out the pause.
	cfg2 := experiment.Default()
	cfg2.Endpoint.FixedSilenceMs = 1200
	res2, err := Run(cfg2, pcm, Options{})
	if err != nil {
		t.Fatal(err)
	}
	a2 := find(res2.Events, telemetry.TTSFirstAudio)
	if len(a2) != 1 {
		t.Fatalf("replies = %d, want 1", len(a2))
	}
	if first2 := clock.SamplesToMs(a2[0].TsSamples); first2 < 3300 {
		t.Fatalf("first audio at %.1f ms; should follow the true end of turn (~3300 ms)", first2)
	}
}

func TestReplayIsDeterministic(t *testing.T) {
	pcm := buildAudio([2]int{300, 0}, [2]int{800, 1}, [2]int{700, 0}, [2]int{800, 1})
	a, err := Run(experiment.Default(), pcm, Options{})
	if err != nil {
		t.Fatal(err)
	}
	b, err := Run(experiment.Default(), pcm, Options{PacketMs: 20})
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(a.Events, b.Events) {
		t.Fatal("two virtual-clock runs of the same input differ")
	}
}

func TestPacketSizeDoesNotChangeTheTimeline(t *testing.T) {
	pcm := buildAudio([2]int{300, 0}, [2]int{800, 1}, [2]int{1500, 0})
	base, _ := Run(experiment.Default(), pcm, Options{PacketMs: 20})
	for _, pk := range []int{10, 40, 60} {
		got, err := Run(experiment.Default(), pcm, Options{PacketMs: pk})
		if err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(base.Events, got.Events) {
			t.Fatalf("packet size %d ms changed the timeline", pk)
		}
	}
}

func TestEventsCarryAcousticTruthAndIDs(t *testing.T) {
	pcm := buildAudio([2]int{320, 0}, [2]int{800, 1}, [2]int{1500, 0})
	res, _ := Run(experiment.Default(), pcm, Options{})
	starts := find(res.Events, telemetry.VADSpeechStart)
	ends := find(res.Events, telemetry.VADSpeechEnd)
	if len(starts) != 1 || len(ends) != 1 {
		t.Fatalf("starts=%d ends=%d", len(starts), len(ends))
	}
	if ms := clock.SamplesToMs(starts[0].TsSamples); ms < 288 || ms > 352 {
		t.Fatalf("speech start at %.1f ms, want ~320", ms)
	}
	// Acoustic end ~1120 ms (+ up to one 32 ms block of quantization).
	if ms := clock.SamplesToMs(ends[0].TsSamples); ms < 1100 || ms > 1160 {
		t.Fatalf("speech end at %.1f ms, want ~1120", ms)
	}
	for _, e := range res.Events {
		if e.TurnID == 0 {
			t.Fatalf("event without turn id: %+v", e)
		}
	}
	commit := find(res.Events, telemetry.TurnCommitted)[0]
	if commit.LatencyMs < 500 || commit.LatencyMs > 540 {
		t.Fatalf("S1 = %.1f ms, want 500 + <32 ms tick quantization", commit.LatencyMs)
	}
}

func TestRejectsInvalidConfig(t *testing.T) {
	cfg := experiment.Default()
	cfg.Endpoint.FixedSilenceMs = 10
	if _, err := Run(cfg, make([]int16, 16000), Options{}); err == nil {
		t.Fatal("expected validation error")
	}
}

func TestRealtimeModeRuns(t *testing.T) {
	if testing.Short() {
		t.Skip("realtime")
	}
	pcm := buildAudio([2]int{200, 0}, [2]int{300, 1}, [2]int{200, 0})
	cfg := experiment.Default()
	cfg.Endpoint.FixedSilenceMs = 256
	res, err := Run(cfg, pcm, Options{Realtime: true, TailMs: 600})
	if err != nil {
		t.Fatal(err)
	}
	if len(find(res.Events, telemetry.TTSFirstAudio)) != 1 {
		t.Fatalf("events = %+v", res.Events)
	}
}

func TestReplayDynamicProbWithPredictor(t *testing.T) {
	// Same 900 ms pause that causes premature reply under fixed-500.
	pcm := buildAudio([2]int{400, 0}, [2]int{1000, 1}, [2]int{900, 0}, [2]int{1000, 1})

	cfg := experiment.Default()
	cfg.Endpoint.Arm = experiment.ArmDynamicProb
	var calls int
	var sawPCM bool
	res, err := Run(cfg, pcm, Options{
		PredictorFactory: func(clk clock.Clock) provider.TurnPredictor {
			return &provider.MockTurnPredictor{
				Clock:   clk,
				Latency: 30 * time.Millisecond,
				Fn: func(req provider.TurnRequest) provider.TurnResult {
					calls++
					if len(req.PCM16) > 0 {
						sawPCM = true
					}
					if calls == 1 {
						// Mid-turn pause: low EOU prob extends wait to 1500 ms.
						return provider.TurnResult{EOUProb: 0.1, ModelVersion: "mock", InferMs: 30}
					}
					// True end of turn: high EOU prob tightens wait to 200 ms.
					return provider.TurnResult{EOUProb: 0.95, ModelVersion: "mock", InferMs: 30}
				},
			}
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if !sawPCM {
		t.Fatal("TurnPredictor did not receive raw PCM16 from audio ring")
	}
	audioEv := find(res.Events, telemetry.TTSFirstAudio)
	if len(audioEv) != 1 {
		t.Fatalf("replies = %d, want 1 (pause waited out, true EOT answered)", len(audioEv))
	}
	if first := clock.SamplesToMs(audioEv[0].TsSamples); first < 3300 {
		t.Fatalf("first audio at %.1f ms; should follow true end of turn (~3300 ms)", first)
	}
}

func TestReplayASRDrivesDynamicLexicalChineseHesitation(t *testing.T) {
	pcm := buildAudio([2]int{400, 0}, [2]int{1000, 1}, [2]int{900, 0}, [2]int{1000, 1})
	cfg := experiment.Default()
	cfg.Endpoint.Arm = experiment.ArmDynamicLexical
	cfg.Endpoint.FixedSilenceMs = 500
	cfg.Endpoint.WMaxMs = 1500

	res, err := Run(cfg, pcm, Options{
		ASREvents: []ASREvent{
			{AtMs: 1200, Text: "嗯那个", Final: true},
			{AtMs: 3100, Text: "好的谢谢", Final: true},
		},
		Classifier: arbiter.NewLexicalClassifier(arbiter.LexicalConfig{
			HesitationWords: []string{"嗯", "那个"},
			TerminalPhrases: []string{"好的谢谢"},
		}),
	})
	if err != nil {
		t.Fatal(err)
	}
	audioEv := find(res.Events, telemetry.TTSFirstAudio)
	if len(audioEv) != 1 {
		t.Fatalf("replies = %d, want 1 (hesitation pause waited out)", len(audioEv))
	}
	if first := clock.SamplesToMs(audioEv[0].TsSamples); first < 3300 {
		t.Fatalf("first audio at %.1f ms; expected after true EOT (~3300 ms)", first)
	}
}

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestReplayVirtualClockWithSyncInferenceClientIsDeterministic(t *testing.T) {
	pcm := buildAudio([2]int{400, 0}, [2]int{1000, 1}, [2]int{900, 0}, [2]int{1000, 1})
	var calls atomic.Int32
	hc := &http.Client{
		Transport: roundTripFunc(func(_ *http.Request) (*http.Response, error) {
			// Simulate real worker wall-clock latency; async goroutine RPC would miss virtual clock.
			time.Sleep(15 * time.Millisecond)
			body := `{"eou_prob":0.95,"model_version":"test","infer_ms":20}`
			if calls.Add(1) == 1 {
				body = `{"eou_prob":0.1,"model_version":"test","infer_ms":20}`
			}
			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     make(http.Header),
				Body:       io.NopCloser(strings.NewReader(body)),
			}, nil
		}),
	}
	cli, err := inference.NewClient(inference.Config{Address: "/run/voice/infer.sock", HTTPClient: hc})
	if err != nil {
		t.Fatal(err)
	}
	cfg := experiment.Default()
	cfg.Endpoint.Arm = experiment.ArmDynamicProb
	res, err := Run(cfg, pcm, Options{Predictor: cli})
	if err != nil {
		t.Fatal(err)
	}
	audioEv := find(res.Events, telemetry.TTSFirstAudio)
	if len(audioEv) != 1 {
		t.Fatalf("replies = %d, want 1 (mid-turn pause waited out via sync RPC)", len(audioEv))
	}
	if first := clock.SamplesToMs(audioEv[0].TsSamples); first < 3300 {
		t.Fatalf("first audio at %.1f ms; expected after true EOT (~3300 ms)", first)
	}
}

type stubSileroRunner struct{ closed atomic.Bool }

func (*stubSileroRunner) RunStep([]float32, []float32) (float32, error) { return 0, nil }
func (s *stubSileroRunner) Close() error                                { s.closed.Store(true); return nil }

func TestReplayClosesSileroVADModel(t *testing.T) {
	runner := &stubSileroRunner{}
	vad.RegisterSileroRunner(func(string) (vad.SileroRunner, error) { return runner, nil })
	t.Cleanup(func() { vad.RegisterSileroRunner(nil) })

	if _, err := Run(experiment.Default(), make([]int16, 1600), Options{
		VADStrategy: vad.StrategySilero,
		TailMs:      100,
	}); err != nil {
		t.Fatal(err)
	}
	if !runner.closed.Load() {
		t.Fatal("SileroRunner.Close() was not called when replay finished")
	}
}

func TestASREventsFromAnnotationNoGroundTruthLeakage(t *testing.T) {
	ann := &dataset.Annotation{
		Lang: "en-US",
		Spans: []dataset.Span{
			{Type: dataset.SpanPause, StartMs: 1000, EndMs: 1800, Text: "No, but I would"},
			{Type: dataset.SpanPause, StartMs: 3000, EndMs: 3150, Text: "and"},
			{Type: dataset.SpanEOT, StartMs: 5000, EndMs: 5000, Text: "No, but I would like to stop."},
		},
	}
	evs := ASREventsFromAnnotation(ann)
	if len(evs) != 5 {
		t.Fatalf("got %d events, want 5: %+v", len(evs), evs)
	}
	if evs[0].AtMs != 1080 || evs[0].Final {
		t.Fatalf("event[0] = %+v, want partial at 1080", evs[0])
	}
	if evs[1].AtMs != 1250 || !evs[1].Final {
		t.Fatalf("event[1] = %+v, want final at 1250", evs[1])
	}
	if evs[2].AtMs != 3080 || evs[2].Final {
		t.Fatalf("event[2] = %+v, want partial-only at 3080 for micro-pause", evs[2])
	}
	if evs[3].AtMs != 5080 || evs[3].Final {
		t.Fatalf("event[3] = %+v, want partial at 5080", evs[3])
	}
	if evs[4].AtMs != 5250 || !evs[4].Final {
		t.Fatalf("event[4] = %+v, want final at 5250", evs[4])
	}
}
