package replay

import (
	"math"
	"math/rand"
	"reflect"
	"testing"

	"github.com/sayhi-captain/voxflow/internal/audio"
	"github.com/sayhi-captain/voxflow/internal/clock"
	"github.com/sayhi-captain/voxflow/internal/experiment"
	"github.com/sayhi-captain/voxflow/internal/telemetry"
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
