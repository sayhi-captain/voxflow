package live

import (
	"context"
	"encoding/json"
	"testing"
	"time"

	"github.com/sayhi-captain/voxflow/internal/session"
	"github.com/sayhi-captain/voxflow/internal/ws"
)

func TestParseWireHz(t *testing.T) {
	for in, want := range map[string]int{"": 16000, "abc": 16000, "4000": 16000, "96000": 16000, "48000": 48000, " 8000 ": 8000, "24000": 24000} {
		if got := ParseWireHz(in); got != want {
			t.Errorf("ParseWireHz(%q)=%d want %d", in, got, want)
		}
	}
}

type stubTransport struct {
	CallTransport
	frames [][]int16
	feed   [][]int16
	got    [][]int16
}

func (s *stubTransport) SendAudio(f []int16)                     { s.frames = append(s.frames, f) }
func (s *stubTransport) OnPlayoutControl(session.PlayoutControl) {}
func (s *stubTransport) ReadLoop(_ context.Context, onAudio func([]int16) error, _ func([]byte) bool) error {
	for _, p := range s.feed {
		if err := onAudio(p); err != nil {
			return err
		}
	}
	return nil
}

func TestWithWireRatesResamplesBothDirections(t *testing.T) {
	if st := (&stubTransport{}); WithWireRates(st, 16000, 16000) != CallTransport(st) {
		t.Fatal("16 kHz must not be wrapped")
	}
	st := &stubTransport{}
	for i := 0; i < 10; i++ {
		st.feed = append(st.feed, make([]int16, 960)) // 20 ms @ 48 kHz
	}
	tr := WithWireRates(st, 48000, 8000)
	var kernel int
	_ = tr.ReadLoop(context.Background(), func(p []int16) error { kernel += len(p); return nil }, nil)
	if kernel < 3000 || kernel > 3300 { // 200 ms @ 16 kHz = 3200
		t.Fatalf("kernel samples %d, want ~3200", kernel)
	}
	var wire int
	for i := 0; i < 10; i++ {
		tr.SendAudio(make([]int16, 320))
	}
	for _, f := range st.frames {
		wire += len(f)
	}
	if wire < 1500 || wire > 1700 { // 200 ms @ 8 kHz = 1600
		t.Fatalf("wire samples %d, want ~1600", wire)
	}
}

func TestReadyAdvertisesNegotiatedRates(t *testing.T) {
	r := newRig(t, nil)
	c, err := ws.Dial(context.Background(), r.url+"?in_hz=48000&out_hz=24000", nil)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	_ = c.SetReadDeadline(time.Now().Add(3 * time.Second))
	for {
		op, data, err := c.ReadMessage()
		if err != nil {
			t.Fatal(err)
		}
		if op != ws.OpText {
			continue
		}
		var m struct {
			Type       string `json:"type"`
			SampleRate int    `json:"sample_rate"`
			InHz       int    `json:"in_hz"`
		}
		if json.Unmarshal(data, &m) == nil && m.Type == "ready" {
			if m.SampleRate != 24000 || m.InHz != 48000 {
				t.Fatalf("ready = %+v, want sample_rate 24000 in_hz 48000", m)
			}
			return
		}
	}
}

func TestPlayoutAckScalesOnlyWhenSampleRateSpecified(t *testing.T) {
	if got := normalizePlayoutAckSamples(16000, 0); got != 16000 {
		t.Fatalf("omitted sample_rate: got %d, want 16000", got)
	}
	if got := normalizePlayoutAckSamples(16000, 16000); got != 16000 {
		t.Fatalf("16 kHz sample_rate: got %d, want 16000", got)
	}
	if got := normalizePlayoutAckSamples(48000, 48000); got != 16000 {
		t.Fatalf("48 kHz sample_rate: got %d, want 16000", got)
	}
	if got := normalizePlayoutAckSamples(12000, 24000); got != 8000 {
		t.Fatalf("24 kHz sample_rate: got %d, want 8000", got)
	}
}
