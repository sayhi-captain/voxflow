package rtc

import (
	"context"
	"errors"
	"io"
	"log/slog"
	"sync"
	"sync/atomic"
	"time"

	"github.com/pion/webrtc/v4"
	"github.com/pion/webrtc/v4/pkg/media"

	"github.com/sayhi-captain/voxflow/internal/live"
	"github.com/sayhi-captain/voxflow/internal/session"
)

// rtcConnectTimeout bounds how long a newly accepted WebRTC PeerConnection may
// remain unconnected (e.g. a client that POSTed /webrtc/offer and vanished
// before ICE/DTLS completes) before its call slot and resources are reclaimed.
const rtcConnectTimeout = 15 * time.Second

// ---- rtcTransport (implements live.CallTransport) --------------------------

type rtcTransport struct {
	pc       *webrtc.PeerConnection
	outTrack *webrtc.TrackLocalStaticSample
	codec    AudioCodec
	fader    *GainFader
	remote   string
	log      *slog.Logger

	dcMu      sync.Mutex
	dc        *webrtc.DataChannel
	dcOpen    bool
	pendingDC [][]byte

	connected    atomic.Bool
	connectTimer *time.Timer

	inAudioCh  chan []int16
	inCtrlCh   chan []byte
	outAudioCh chan []int16
	doneCh     chan struct{}
	closeOnce  sync.Once
}

var _ live.CallTransport = (*rtcTransport)(nil)

func newRTCTransport(pc *webrtc.PeerConnection, outTrack *webrtc.TrackLocalStaticSample, codec AudioCodec, remote string, log *slog.Logger) *rtcTransport {
	tr := &rtcTransport{
		pc:         pc,
		outTrack:   outTrack,
		codec:      codec,
		fader:      NewGainFader(),
		remote:     remote,
		log:        log,
		inAudioCh:  make(chan []int16, 128),
		inCtrlCh:   make(chan []byte, 64),
		outAudioCh: make(chan []int16, 64),
		doneCh:     make(chan struct{}),
	}

	tr.connectTimer = time.AfterFunc(rtcConnectTimeout, func() {
		if !tr.connected.Load() {
			tr.log.LogAttrs(context.Background(), slog.LevelWarn, "webrtc_connect_timeout",
				slog.String("remote", tr.remote),
				slog.Duration("timeout", rtcConnectTimeout),
			)
			tr.Close()
		}
	})

	pc.OnConnectionStateChange(func(st webrtc.PeerConnectionState) {
		switch st {
		case webrtc.PeerConnectionStateConnected:
			tr.markConnected()
		case webrtc.PeerConnectionStateFailed,
			webrtc.PeerConnectionStateClosed,
			webrtc.PeerConnectionStateDisconnected:
			tr.Close()
		}
	})

	pc.OnDataChannel(func(dc *webrtc.DataChannel) {
		if dc.Label() != "voxflow" {
			return
		}
		dc.OnOpen(func() {
			tr.markConnected()
			tr.dcMu.Lock()
			tr.dc = dc
			tr.dcOpen = true
			queued := tr.pendingDC
			tr.pendingDC = nil
			tr.dcMu.Unlock()
			for _, msg := range queued {
				_ = dc.SendText(string(msg))
			}
		})
		dc.OnMessage(func(msg webrtc.DataChannelMessage) {
			data := append([]byte(nil), msg.Data...)
			select {
			case tr.inCtrlCh <- data:
			case <-tr.doneCh:
			default:
			}
		})
		dc.OnClose(func() {
			tr.Close()
		})
	})

	pc.OnTrack(func(remoteTrack *webrtc.TrackRemote, _ *webrtc.RTPReceiver) {
		if remoteTrack.Kind() != webrtc.RTPCodecTypeAudio {
			return
		}
		tr.markConnected()
		go tr.readRemoteTrack(remoteTrack)
	})

	go tr.writeAudioLoop()
	return tr
}

func (tr *rtcTransport) markConnected() {
	if tr.connected.CompareAndSwap(false, true) && tr.connectTimer != nil {
		tr.connectTimer.Stop()
	}
}

func (tr *rtcTransport) RemoteAddr() string    { return tr.remote }
func (tr *rtcTransport) TransportName() string { return "webrtc/" + tr.codec.MimeType() }

func (tr *rtcTransport) SendJSON(data []byte) {
	cp := append([]byte(nil), data...)
	tr.dcMu.Lock()
	if tr.dcOpen && tr.dc != nil {
		dc := tr.dc
		tr.dcMu.Unlock()
		_ = dc.SendText(string(cp))
		return
	}
	if len(tr.pendingDC) < 128 {
		tr.pendingDC = append(tr.pendingDC, cp)
	}
	tr.dcMu.Unlock()
}

func (tr *rtcTransport) SendAudio(frame []int16) {
	cp := make([]int16, len(frame))
	copy(cp, frame)
	select {
	case tr.outAudioCh <- cp:
	case <-tr.doneCh:
	default:
	}
}

func (tr *rtcTransport) OnNewGeneration(genID uint64) {
	tr.fader.SetGen(genID)
}

func (tr *rtcTransport) OnPlayoutControl(ctrl session.PlayoutControl) {
	switch ctrl.Action {
	case session.PlayoutDuck:
		tr.fader.Duck(ctrl.GenID, ctrl.Gain, ctrl.RampMs)
	case session.PlayoutResume:
		tr.fader.Resume(ctrl.GenID, ctrl.RampMs)
	case session.PlayoutFlush:
		tr.fader.Flush(ctrl.GenID, ctrl.FadeOutMs)
		// Drain stale queued outbound frames so only the fade-out tail plays.
		for {
			select {
			case <-tr.outAudioCh:
			default:
				return
			}
		}
	}
}

func (tr *rtcTransport) writeAudioLoop() {
	faded := make([]int16, FrameSamples20ms)
	pkt := make([]byte, 1500)
	for {
		select {
		case <-tr.doneCh:
			return
		case frame := <-tr.outAudioCh:
			if len(frame) == 0 {
				continue
			}
			if cap(faded) < len(frame) {
				faded = make([]int16, len(frame))
			}
			faded = faded[:len(frame)]
			if !tr.fader.Process(frame, faded) {
				continue
			}
			n, err := tr.codec.Encode(faded, pkt)
			if err != nil || n == 0 {
				continue
			}
			dur := time.Duration(len(frame)) * time.Second / InternalSampleRate
			_ = tr.outTrack.WriteSample(media.Sample{
				Data:     pkt[:n],
				Duration: dur,
			})
		}
	}
}

func (tr *rtcTransport) readRemoteTrack(remoteTrack *webrtc.TrackRemote) {
	// Buffer large enough for up to 60 ms @ 16 kHz (960 samples).
	pcmBuf := make([]int16, FrameSamples20ms*4)
	for {
		pkt, _, err := remoteTrack.ReadRTP()
		if err != nil {
			if !errors.Is(err, io.EOF) {
				select {
				case <-tr.doneCh:
				default:
					tr.log.LogAttrs(context.Background(), slog.LevelDebug, "webrtc_track_read_ended", slog.String("err", err.Error()))
				}
			}
			return
		}
		if len(pkt.Payload) == 0 {
			continue
		}
		n, err := tr.codec.Decode(pkt.Payload, pcmBuf)
		if err != nil || n <= 0 {
			continue
		}
		out := make([]int16, n)
		copy(out, pcmBuf[:n])
		select {
		case tr.inAudioCh <- out:
		case <-tr.doneCh:
			return
		default:
			// Drop oldest if consumer is briefly behind to avoid stalling RTP read.
		}
	}
}

func (tr *rtcTransport) ReadLoop(ctx context.Context, onAudio func(pcm []int16) error, onControl func(data []byte) bool) error {
	for {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-tr.doneCh:
			return io.EOF
		case ctrl := <-tr.inCtrlCh:
			if onControl(ctrl) {
				return nil
			}
		case pcm := <-tr.inAudioCh:
			if err := onAudio(pcm); err != nil {
				return err
			}
		}
	}
}

func (tr *rtcTransport) Close() {
	tr.closeOnce.Do(func() {
		if tr.connectTimer != nil {
			tr.connectTimer.Stop()
		}
		close(tr.doneCh)
		tr.dcMu.Lock()
		tr.dcOpen = false
		tr.dc = nil
		tr.dcMu.Unlock()
		_ = tr.pc.Close()
		tr.codec.Close()
	})
}
