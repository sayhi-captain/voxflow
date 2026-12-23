package telephony

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/sayhi-captain/voxflow/internal/audio"
	"github.com/sayhi-captain/voxflow/internal/ws"
)

type fakeTextConn struct {
	mu     sync.Mutex
	in     []string
	idx    int
	out    []string
	closed bool
}

func (f *fakeTextConn) ReadMessage() (int, []byte, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.closed || f.idx >= len(f.in) {
		return 0, nil, io.EOF
	}
	msg := f.in[f.idx]
	f.idx++
	return ws.OpText, []byte(msg), nil
}

func (f *fakeTextConn) WriteText(s string) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.closed {
		return errors.New("closed")
	}
	f.out = append(f.out, s)
	return nil
}

func (f *fakeTextConn) Close() error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.closed = true
	return nil
}

func (f *fakeTextConn) sent() []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]string(nil), f.out...)
}

func makeSine(freqHz, sr float64, n int, amp float64) []int16 {
	out := make([]int16, n)
	for i := 0; i < n; i++ {
		out[i] = int16(math.Round(amp * math.Sin(2.0*math.Pi*freqHz*float64(i)/sr)))
	}
	return out
}

func TestTwilioAdapterLifecycleAndAudio(t *testing.T) {
	// 20 ms of 1 kHz tone at 8 kHz -> 160 μ-law bytes -> 320 PCM16 samples at 16 kHz.
	inTone8k := makeSine(1000, audio.TelephonySampleRate, 160, 12000)
	inPayload := base64.StdEncoding.EncodeToString(audio.EncodeMuLaw(inTone8k))

	conn := &fakeTextConn{
		in: []string{
			`{"event":"connected","protocol":"Call","version":"1.0.0"}`,
			`{"event":"start","sequenceNumber":"1","streamSid":"MZ123","start":{"streamSid":"MZ123","accountSid":"AC1","callSid":"CA1","tracks":["inbound"],"customParameters":{"lang":"en-US"},"mediaFormat":{"encoding":"audio/x-mulaw","sampleRate":8000,"channels":1}}}`,
			`{"event":"media","sequenceNumber":"2","streamSid":"MZ123","media":{"track":"inbound","chunk":"1","timestamp":"20","payload":"` + inPayload + `"}}`,
			`{"event":"media","sequenceNumber":"3","streamSid":"MZ123","media":{"track":"outbound","chunk":"2","timestamp":"40","payload":"` + inPayload + `"}}`,
			`{"event":"mark","sequenceNumber":"4","streamSid":"MZ123","mark":{"name":"utt-1"}}`,
			`{"event":"dtmf","sequenceNumber":"5","streamSid":"MZ123","dtmf":{"track":"inbound","digit":"9"}}`,
			`{"event":"stop","sequenceNumber":"6","streamSid":"MZ123","stop":{"accountSid":"AC1","callSid":"CA1"}}`,
		},
	}

	var (
		gotProto, gotVer string
		gotStart         TwilioStartMetadata
		gotAudio         [][]int16
		gotMarks         []string
		gotDigits        []string
		gotStop          TwilioStopMetadata
	)

	var adapter *TwilioAdapter
	adapter = NewTwilioAdapter(conn, TwilioCallbacks{
		OnConnected: func(protocol, version string) {
			gotProto, gotVer = protocol, version
		},
		OnStart: func(meta TwilioStartMetadata) {
			gotStart = meta
			// Send outbound audio + mark + barge-in clear once stream has started.
			out16k := makeSine(800, audio.SampleRate, 320, 10000)
			if err := adapter.SendAudio(out16k); err != nil {
				t.Errorf("SendAudio failed: %v", err)
			}
			if err := adapter.SendMark("utt-1"); err != nil {
				t.Errorf("SendMark failed: %v", err)
			}
			if err := adapter.SendClear(); err != nil {
				t.Errorf("SendClear failed: %v", err)
			}
		},
		OnAudio: func(pcm16k []int16) {
			gotAudio = append(gotAudio, append([]int16(nil), pcm16k...))
		},
		OnMark: func(name string) {
			gotMarks = append(gotMarks, name)
		},
		OnDTMF: func(digit string) {
			gotDigits = append(gotDigits, digit)
		},
		OnStop: func(meta TwilioStopMetadata) {
			gotStop = meta
		},
	})

	// Before start, SendAudio and SendClear must return ErrStreamNotStarted.
	if err := adapter.SendAudio([]int16{1, 2}); !errors.Is(err, ErrStreamNotStarted) {
		t.Fatalf("SendAudio before start err = %v, want ErrStreamNotStarted", err)
	}
	if err := adapter.SendClear(); !errors.Is(err, ErrStreamNotStarted) {
		t.Fatalf("SendClear before start err = %v, want ErrStreamNotStarted", err)
	}

	if err := adapter.Run(context.Background()); err != nil {
		t.Fatalf("Run returned error: %v", err)
	}

	if gotProto != "Call" || gotVer != "1.0.0" {
		t.Fatalf("connected = (%q, %q), want (Call, 1.0.0)", gotProto, gotVer)
	}
	if gotStart.StreamSID != "MZ123" || gotStart.CallSID != "CA1" || gotStart.CustomParameters["lang"] != "en-US" {
		t.Fatalf("unexpected start metadata: %+v", gotStart)
	}
	if len(gotAudio) != 1 {
		t.Fatalf("received %d audio frames (outbound track should be ignored), want 1", len(gotAudio))
	}
	if len(gotAudio[0]) != 320 {
		t.Fatalf("upsampled frame len = %d, want 320", len(gotAudio[0]))
	}
	if len(gotMarks) != 1 || gotMarks[0] != "utt-1" {
		t.Fatalf("marks = %v, want [utt-1]", gotMarks)
	}
	if len(gotDigits) != 1 || gotDigits[0] != "9" {
		t.Fatalf("dtmf = %v, want [9]", gotDigits)
	}
	if gotStop.StreamSID != "MZ123" || gotStop.CallSID != "CA1" {
		t.Fatalf("stop metadata = %+v", gotStop)
	}

	// Verify outbound frames: media, mark, clear.
	sent := conn.sent()
	if len(sent) != 3 {
		t.Fatalf("sent %d outbound messages, want 3: %v", len(sent), sent)
	}

	var outMedia twilioOutboundMedia
	if err := json.Unmarshal([]byte(sent[0]), &outMedia); err != nil {
		t.Fatalf("unmarshal outbound media: %v", err)
	}
	if outMedia.Event != "media" || outMedia.StreamSID != "MZ123" {
		t.Fatalf("unexpected outbound media envelope: %+v", outMedia)
	}
	decodedMuLaw, err := base64.StdEncoding.DecodeString(outMedia.Media.Payload)
	if err != nil {
		t.Fatalf("decode outbound mulaw base64: %v", err)
	}
	if len(decodedMuLaw) != 160 {
		t.Fatalf("outbound mulaw len = %d, want 160", len(decodedMuLaw))
	}

	var outMark twilioOutboundMark
	if err := json.Unmarshal([]byte(sent[1]), &outMark); err != nil {
		t.Fatalf("unmarshal outbound mark: %v", err)
	}
	if outMark.Event != "mark" || outMark.StreamSID != "MZ123" || outMark.Mark.Name != "utt-1" {
		t.Fatalf("unexpected outbound mark: %+v", outMark)
	}

	var outClear twilioOutboundClear
	if err := json.Unmarshal([]byte(sent[2]), &outClear); err != nil {
		t.Fatalf("unmarshal outbound clear: %v", err)
	}
	if outClear.Event != "clear" || outClear.StreamSID != "MZ123" {
		t.Fatalf("unexpected outbound clear: %+v", outClear)
	}
}

func TestTwilioAdapterInvalidInputs(t *testing.T) {
	t.Run("bad json", func(t *testing.T) {
		conn := &fakeTextConn{in: []string{`{not-json`}}
		a := NewTwilioAdapter(conn, TwilioCallbacks{})
		if err := a.Run(context.Background()); err == nil {
			t.Fatal("expected error for invalid JSON")
		}
	})

	t.Run("bad base64", func(t *testing.T) {
		conn := &fakeTextConn{in: []string{
			`{"event":"media","streamSid":"MZ1","media":{"track":"inbound","payload":"%%%invalid%%%"}}`,
		}}
		a := NewTwilioAdapter(conn, TwilioCallbacks{})
		if err := a.Run(context.Background()); err == nil {
			t.Fatal("expected error for invalid base64 payload")
		}
	})
}

func TestTwilioAdapterOverRealWebSocket(t *testing.T) {
	upgrader := ws.Upgrader{CheckOrigin: func(*http.Request) bool { return true }}
	audioCh := make(chan []int16, 4)
	doneCh := make(chan error, 1)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		c, err := upgrader.Accept(w, r)
		if err != nil {
			doneCh <- err
			return
		}
		defer func() { _ = c.Close() }()
		var adapter *TwilioAdapter
		adapter = NewTwilioAdapter(c, TwilioCallbacks{
			OnAudio: func(pcm16k []int16) {
				audioCh <- pcm16k
				// Echo back downsampled audio + clear on barge-in.
				_ = adapter.SendAudio(pcm16k)
				_ = adapter.SendClear()
			},
		})
		doneCh <- adapter.Run(r.Context())
	}))
	defer srv.Close()

	wsURL := "ws" + strings.TrimPrefix(srv.URL, "http")
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	client, err := ws.Dial(ctx, wsURL, nil)
	if err != nil {
		t.Fatalf("ws.Dial: %v", err)
	}
	defer func() { _ = client.Close() }()

	if err := client.WriteText(`{"event":"start","streamSid":"MZ-WS","start":{"streamSid":"MZ-WS","callSid":"CA-WS"}}`); err != nil {
		t.Fatalf("write start: %v", err)
	}
	payload := base64.StdEncoding.EncodeToString(audio.EncodeMuLaw(makeSine(1000, 8000, 160, 12000)))
	if err := client.WriteText(`{"event":"media","streamSid":"MZ-WS","media":{"track":"inbound","payload":"` + payload + `"}}`); err != nil {
		t.Fatalf("write media: %v", err)
	}

	// Expect server to send back media and clear events.
	_, msg1, err := client.ReadMessage()
	if err != nil {
		t.Fatalf("read media response: %v", err)
	}
	if !strings.Contains(string(msg1), `"event":"media"`) || !strings.Contains(string(msg1), `"streamSid":"MZ-WS"`) {
		t.Fatalf("unexpected msg1: %s", msg1)
	}

	_, msg2, err := client.ReadMessage()
	if err != nil {
		t.Fatalf("read clear response: %v", err)
	}
	if !strings.Contains(string(msg2), `"event":"clear"`) || !strings.Contains(string(msg2), `"streamSid":"MZ-WS"`) {
		t.Fatalf("unexpected msg2: %s", msg2)
	}

	if err := client.WriteText(`{"event":"stop","streamSid":"MZ-WS"}`); err != nil {
		t.Fatalf("write stop: %v", err)
	}

	select {
	case pcm := <-audioCh:
		if len(pcm) != 320 {
			t.Fatalf("server received %d samples, want 320", len(pcm))
		}
	case <-ctx.Done():
		t.Fatal("timed out waiting for server OnAudio")
	}

	select {
	case err := <-doneCh:
		if err != nil {
			t.Fatalf("server Run error: %v", err)
		}
	case <-ctx.Done():
		t.Fatal("timed out waiting for server Run to finish")
	}
}
