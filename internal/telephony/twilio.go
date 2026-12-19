// Package telephony implements PSTN / SIP media-stream adapters (such as
// Twilio Media Streams) decoupled from internal/session via callbacks.
package telephony

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"sync"

	"github.com/sayhi-captain/voxflow/internal/audio"
	"github.com/sayhi-captain/voxflow/internal/ws"
)

// ErrStreamNotStarted is returned when SendAudio, SendClear, or SendMark is
// called before a Twilio "start" event has provided a streamSid.
var ErrStreamNotStarted = errors.New("telephony: twilio stream not started")

// TextConn is the minimal WebSocket transport interface required by
// TwilioAdapter. *ws.Conn satisfies this interface directly.
type TextConn interface {
	ReadMessage() (int, []byte, error)
	WriteText(string) error
	Close() error
}

// TwilioMediaFormat describes the audio encoding negotiated in the "start" event.
type TwilioMediaFormat struct {
	Encoding   string `json:"encoding"`
	SampleRate int    `json:"sampleRate"`
	Channels   int    `json:"channels"`
}

// TwilioStartMetadata holds metadata delivered by Twilio's "start" event.
type TwilioStartMetadata struct {
	StreamSID        string            `json:"streamSid"`
	AccountSID       string            `json:"accountSid"`
	CallSID          string            `json:"callSid"`
	Tracks           []string          `json:"tracks,omitempty"`
	CustomParameters map[string]string `json:"customParameters,omitempty"`
	MediaFormat      TwilioMediaFormat `json:"mediaFormat"`
}

// TwilioStopMetadata holds metadata delivered by Twilio's "stop" event.
type TwilioStopMetadata struct {
	StreamSID  string `json:"streamSid"`
	AccountSID string `json:"accountSid"`
	CallSID    string `json:"callSid"`
}

// TwilioCallbacks decouples TwilioAdapter from session orchestration.
// All callbacks are optional (nil callbacks are safely skipped).
type TwilioCallbacks struct {
	OnConnected func(protocol, version string)
	OnStart     func(meta TwilioStartMetadata)
	// OnAudio receives decoded 16 kHz mono PCM16 audio upsampled from Twilio's
	// 8 kHz G.711 μ-law inbound media stream.
	OnAudio func(pcm16k []int16)
	OnMark  func(name string)
	OnDTMF  func(digit string)
	OnStop  func(meta TwilioStopMetadata)
}

// TwilioAdapter bridges a Twilio Media Streams WebSocket connection with
// voxflow's 16 kHz PCM16 audio pipeline.
type TwilioAdapter struct {
	conn TextConn
	cb   TwilioCallbacks

	upsampler   *audio.Upsampler8To16
	downsampler *audio.Downsampler16To8

	mu        sync.Mutex // guards streamSID, downsampler, and outbound writes
	streamSID string
}

// NewTwilioAdapter creates a Twilio Media Streams adapter around conn.
func NewTwilioAdapter(conn TextConn, cb TwilioCallbacks) *TwilioAdapter {
	return &TwilioAdapter{
		conn:        conn,
		cb:          cb,
		upsampler:   audio.NewUpsampler8To16(),
		downsampler: audio.NewDownsampler16To8(),
	}
}

// StreamSID returns the Twilio streamSid received from the "start" event,
// or an empty string if the stream has not started yet.
func (a *TwilioAdapter) StreamSID() string {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.streamSID
}

// Run reads and dispatches Twilio Media Streams JSON events until a "stop"
// event is received, the peer closes the connection, or ctx is cancelled.
func (a *TwilioAdapter) Run(ctx context.Context) error {
	done := make(chan struct{})
	defer close(done)

	go func() {
		select {
		case <-ctx.Done():
			_ = a.conn.Close()
		case <-done:
		}
	}()

	for {
		op, payload, err := a.conn.ReadMessage()
		if err != nil {
			if ctx.Err() != nil {
				return ctx.Err()
			}
			var closeErr *ws.CloseError
			if errors.Is(err, io.EOF) || errors.Is(err, net.ErrClosed) || errors.As(err, &closeErr) {
				return nil
			}
			return err
		}
		if op != ws.OpText {
			continue
		}
		stopped, err := a.handleEvent(payload)
		if err != nil {
			return err
		}
		if stopped {
			return nil
		}
	}
}

type twilioInboundEnvelope struct {
	Event          string `json:"event"`
	SequenceNumber string `json:"sequenceNumber,omitempty"`
	StreamSID      string `json:"streamSid,omitempty"`
	Protocol       string `json:"protocol,omitempty"`
	Version        string `json:"version,omitempty"`

	Start *TwilioStartMetadata `json:"start,omitempty"`
	Media *struct {
		Track     string `json:"track,omitempty"`
		Chunk     string `json:"chunk,omitempty"`
		Timestamp string `json:"timestamp,omitempty"`
		Payload   string `json:"payload"`
	} `json:"media,omitempty"`
	Mark *struct {
		Name string `json:"name"`
	} `json:"mark,omitempty"`
	DTMF *struct {
		Track string `json:"track,omitempty"`
		Digit string `json:"digit"`
	} `json:"dtmf,omitempty"`
	Stop *TwilioStopMetadata `json:"stop,omitempty"`
}

func (a *TwilioAdapter) handleEvent(raw []byte) (stopped bool, err error) {
	var env twilioInboundEnvelope
	if err := json.Unmarshal(raw, &env); err != nil {
		return false, fmt.Errorf("telephony: decode twilio event: %w", err)
	}

	switch env.Event {
	case "connected":
		if a.cb.OnConnected != nil {
			a.cb.OnConnected(env.Protocol, env.Version)
		}

	case "start":
		var meta TwilioStartMetadata
		if env.Start != nil {
			meta = *env.Start
		}
		if meta.StreamSID == "" {
			meta.StreamSID = env.StreamSID
		}
		a.mu.Lock()
		a.streamSID = meta.StreamSID
		a.downsampler.Reset()
		a.mu.Unlock()
		a.upsampler.Reset()
		if a.cb.OnStart != nil {
			a.cb.OnStart(meta)
		}

	case "media":
		if env.Media == nil || env.Media.Payload == "" {
			return false, nil
		}
		// Only forward inbound caller audio when track is specified.
		if env.Media.Track != "" && env.Media.Track != "inbound" {
			return false, nil
		}
		mulaw, err := base64.StdEncoding.DecodeString(env.Media.Payload)
		if err != nil {
			return false, fmt.Errorf("telephony: decode mulaw base64: %w", err)
		}
		if len(mulaw) == 0 {
			return false, nil
		}
		pcm8k := audio.DecodeMuLaw(mulaw)
		pcm16k := a.upsampler.Process(pcm8k)
		if a.cb.OnAudio != nil {
			a.cb.OnAudio(pcm16k)
		}

	case "mark":
		if env.Mark != nil && a.cb.OnMark != nil {
			a.cb.OnMark(env.Mark.Name)
		}

	case "dtmf":
		if env.DTMF != nil && a.cb.OnDTMF != nil {
			a.cb.OnDTMF(env.DTMF.Digit)
		}

	case "stop":
		var meta TwilioStopMetadata
		if env.Stop != nil {
			meta = *env.Stop
		}
		if meta.StreamSID == "" {
			meta.StreamSID = env.StreamSID
		}
		if meta.StreamSID == "" {
			meta.StreamSID = a.StreamSID()
		}
		if a.cb.OnStop != nil {
			a.cb.OnStop(meta)
		}
		return true, nil
	}

	return false, nil
}

type twilioOutboundMedia struct {
	Event     string `json:"event"`
	StreamSID string `json:"streamSid"`
	Media     struct {
		Payload string `json:"payload"`
	} `json:"media"`
}

type twilioOutboundClear struct {
	Event     string `json:"event"`
	StreamSID string `json:"streamSid"`
}

type twilioOutboundMark struct {
	Event     string `json:"event"`
	StreamSID string `json:"streamSid"`
	Mark      struct {
		Name string `json:"name"`
	} `json:"mark"`
}

// SendAudio downsamples 16 kHz PCM16 audio to 8 kHz G.711 μ-law, base64-encodes
// it, and transmits a Twilio outbound "media" event. Safe for concurrent use.
func (a *TwilioAdapter) SendAudio(pcm16k []int16) error {
	if len(pcm16k) == 0 {
		return nil
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.streamSID == "" {
		return ErrStreamNotStarted
	}
	pcm8k := a.downsampler.Process(pcm16k)
	if len(pcm8k) == 0 {
		return nil
	}
	mulaw := audio.EncodeMuLaw(pcm8k)
	var msg twilioOutboundMedia
	msg.Event = "media"
	msg.StreamSID = a.streamSID
	msg.Media.Payload = base64.StdEncoding.EncodeToString(mulaw)
	raw, err := json.Marshal(msg)
	if err != nil {
		return err
	}
	return a.conn.WriteText(string(raw))
}

// SendClear transmits a Twilio "clear" event to immediately flush buffered
// outbound audio on barge-in, and resets the outbound downsampler filter state.
func (a *TwilioAdapter) SendClear() error {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.streamSID == "" {
		return ErrStreamNotStarted
	}
	a.downsampler.Reset()
	msg := twilioOutboundClear{
		Event:     "clear",
		StreamSID: a.streamSID,
	}
	raw, err := json.Marshal(msg)
	if err != nil {
		return err
	}
	return a.conn.WriteText(string(raw))
}

// SendMark transmits a Twilio "mark" event to track outbound audio playback completion.
func (a *TwilioAdapter) SendMark(name string) error {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.streamSID == "" {
		return ErrStreamNotStarted
	}
	var msg twilioOutboundMark
	msg.Event = "mark"
	msg.StreamSID = a.streamSID
	msg.Mark.Name = name
	raw, err := json.Marshal(msg)
	if err != nil {
		return err
	}
	return a.conn.WriteText(string(raw))
}
