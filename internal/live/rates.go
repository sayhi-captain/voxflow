package live

import (
	"context"
	"strconv"
	"strings"
	"sync"

	"github.com/sayhi-captain/voxflow/internal/audio"
	"github.com/sayhi-captain/voxflow/internal/session"
)

// Wire sample-rate bounds accepted at the transport edge.
const (
	MinWireHz     = 8000
	MaxWireHz     = 48000
	DefaultWireHz = audio.SampleRate
)

// ParseWireHz parses a client-requested wire rate. Empty or out-of-range
// values fall back to the 16 kHz kernel rate, so clients that do not negotiate
// keep working unchanged.
func ParseWireHz(s string) int {
	hz, err := strconv.Atoi(strings.TrimSpace(s))
	if err != nil || hz < MinWireHz || hz > MaxWireHz {
		return DefaultWireHz
	}
	return hz
}

// wireRates is implemented by transports that carry non-16 kHz audio.
type wireRates interface{ WireRates() (inHz, outHz int) }

func wireRatesOf(tr CallTransport) (inHz, outHz int) {
	if w, ok := tr.(wireRates); ok {
		return w.WireRates()
	}
	return DefaultWireHz, DefaultWireHz
}

// rateTransport converts between a transport's negotiated wire rates and the
// 16 kHz kernel rate.
type rateTransport struct {
	CallTransport
	inHz, outHz int
	up          *audio.Resampler // wire in_hz  -> 16 kHz (ReadLoop goroutine)
	downMu      sync.Mutex       // guards down across pacer SendAudio & session Flush
	down        *audio.Resampler // 16 kHz -> wire out_hz
}

// WithWireRates wraps tr so that inbound audio at inHz and outbound audio at
// outHz are resampled to/from the 16 kHz kernel. Equal-to-16 kHz rates return
// tr unchanged.
func WithWireRates(tr CallTransport, inHz, outHz int) CallTransport {
	if inHz == DefaultWireHz && outHz == DefaultWireHz {
		return tr
	}
	return &rateTransport{
		CallTransport: tr, inHz: inHz, outHz: outHz,
		up:   audio.NewResampler(inHz, DefaultWireHz),
		down: audio.NewResampler(DefaultWireHz, outHz),
	}
}

func (t *rateTransport) WireRates() (int, int) { return t.inHz, t.outHz }

func (t *rateTransport) SendAudio(frame []int16) {
	t.downMu.Lock()
	out := t.down.Process(frame)
	t.downMu.Unlock()
	if len(out) > 0 {
		t.CallTransport.SendAudio(out)
	}
}

func (t *rateTransport) OnPlayoutControl(c session.PlayoutControl) {
	if c.Action == session.PlayoutFlush {
		t.downMu.Lock()
		t.down.Reset()
		t.downMu.Unlock()
	}
	t.CallTransport.OnPlayoutControl(c)
}

func (t *rateTransport) ReadLoop(ctx context.Context, onAudio func([]int16) error, onControl func([]byte) bool) error {
	return t.CallTransport.ReadLoop(ctx, func(pcm []int16) error {
		return onAudio(t.up.Process(pcm))
	}, onControl)
}
