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

// defaultRTCDisconnectGrace gives transient ICE disconnects (Wi-Fi/cellular
// handoffs, brief NAT rebinds, or client-initiated /rtc/restart) time to
// recover before tearing down the call.
const defaultRTCDisconnectGrace = 12 * time.Second

// ---- rtcTransport (implements live.CallTransport) --------------------------

type rtcTransport struct {
	ctx      context.Context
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

	connected       atomic.Bool
	disconnectGrace time.Duration
	stateMu         sync.Mutex
	connectTimer    *time.Timer
	disconnectTimer *time.Timer
	disconnectSeq   uint64

	inAudioCh  chan []int16
	inCtrlCh   chan []byte
	outAudioCh chan []int16
	doneCh     chan struct{}
	closeOnce  sync.Once
}

var _ live.CallTransport = (*rtcTransport)(nil)

type rtcTransportConfig struct {
	PC              *webrtc.PeerConnection
	OutTrack        *webrtc.TrackLocalStaticSample
	Codec           AudioCodec
	Remote          string
	DisconnectGrace time.Duration
	ConnectTimeout  time.Duration
	Log             *slog.Logger
}

func newRTCTransport(ctx context.Context, cfg rtcTransportConfig) *rtcTransport {
	disconnectGrace := cfg.DisconnectGrace
	if disconnectGrace <= 0 {
		disconnectGrace = defaultRTCDisconnectGrace
	}
	connectTimeout := cfg.ConnectTimeout
	if connectTimeout <= 0 {
		connectTimeout = rtcConnectTimeout
	}
	pc := cfg.PC
	tr := &rtcTransport{
		ctx:             ctx,
		pc:              pc,
		outTrack:        cfg.OutTrack,
		codec:           cfg.Codec,
		fader:           NewGainFader(),
		remote:          cfg.Remote,
		log:             cfg.Log,
		disconnectGrace: disconnectGrace,
		inAudioCh:       make(chan []int16, 128),
		inCtrlCh:        make(chan []byte, 64),
		outAudioCh:      make(chan []int16, 64),
		doneCh:          make(chan struct{}),
	}

	tr.stateMu.Lock()
	tr.connectTimer = time.AfterFunc(connectTimeout, func() {
		if !tr.connected.Load() {
			tr.log.LogAttrs(tr.ctx, slog.LevelWarn, "webrtc_connect_timeout",
				slog.String("remote", tr.remote),
				slog.Duration("timeout", connectTimeout),
			)
			tr.Close()
		}
	})
	tr.stateMu.Unlock()

	pc.OnConnectionStateChange(tr.handleConnectionState)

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

func (tr *rtcTransport) handleConnectionState(st webrtc.PeerConnectionState) {
	switch st {
	case webrtc.PeerConnectionStateConnected:
		tr.markConnected()
		tr.cancelDisconnectTimer()
	case webrtc.PeerConnectionStateDisconnected, webrtc.PeerConnectionStateFailed:
		tr.armDisconnectTimer(st)
	case webrtc.PeerConnectionStateClosed:
		tr.Close()
	}
}

func (tr *rtcTransport) armDisconnectTimer(st webrtc.PeerConnectionState) {
	tr.stateMu.Lock()
	defer tr.stateMu.Unlock()
	select {
	case <-tr.doneCh:
		return
	default:
	}
	if tr.disconnectTimer != nil {
		return
	}
	grace := tr.disconnectGrace
	if grace <= 0 {
		grace = defaultRTCDisconnectGrace
	}
	tr.disconnectSeq++
	seq := tr.disconnectSeq
	tr.disconnectTimer = time.AfterFunc(grace, func() {
		tr.stateMu.Lock()
		stale := tr.disconnectSeq != seq || tr.disconnectTimer == nil
		if !stale {
			tr.disconnectTimer = nil
		}
		tr.stateMu.Unlock()
		if stale {
			return
		}
		select {
		case <-tr.doneCh:
			return
		default:
		}
		tr.log.LogAttrs(tr.ctx, slog.LevelWarn, "webrtc_disconnect_timeout",
			slog.String("remote", tr.remote),
			slog.String("state", st.String()),
			slog.Duration("grace", grace),
		)
		tr.Close()
	})
}

func (tr *rtcTransport) cancelDisconnectTimer() {
	tr.stateMu.Lock()
	tr.disconnectSeq++
	if tr.disconnectTimer != nil {
		tr.disconnectTimer.Stop()
		tr.disconnectTimer = nil
	}
	tr.stateMu.Unlock()
}

func (tr *rtcTransport) stopConnectTimer() {
	tr.stateMu.Lock()
	if tr.connectTimer != nil {
		tr.connectTimer.Stop()
		tr.connectTimer = nil
	}
	tr.stateMu.Unlock()
}

func (tr *rtcTransport) markConnected() {
	if tr.connected.CompareAndSwap(false, true) {
		tr.stopConnectTimer()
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
					tr.log.LogAttrs(tr.ctx, slog.LevelDebug, "webrtc_track_read_ended", slog.String("err", err.Error()))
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
		close(tr.doneCh)
		tr.stopConnectTimer()
		tr.cancelDisconnectTimer()
		tr.dcMu.Lock()
		tr.dcOpen = false
		tr.dc = nil
		tr.dcMu.Unlock()
		if tr.pc != nil {
			_ = tr.pc.Close()
		}
		if tr.codec != nil {
			tr.codec.Close()
		}
	})
}
