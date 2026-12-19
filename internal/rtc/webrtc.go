package rtc

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/pion/webrtc/v4"
	"github.com/pion/webrtc/v4/pkg/media"

	"github.com/sayhi-captain/voxflow/internal/live"
	"github.com/sayhi-captain/voxflow/internal/session"
)

// Config configures the Pion WebRTC server endpoint.
type Config struct {
	// Port is the single UDP + TCP port used for ICE multiplexing (default 8081).
	// Set to 0 to let the OS assign ephemeral ports.
	Port int
	// NAT1To1IP advertises a fixed host candidate IP (e.g. "127.0.0.1" for
	// Docker Desktop on macOS or the public server IP in production).
	NAT1To1IP string
	// ICEServers lists optional STUN/TURN URLs (e.g. "stun:stun.l.google.com:19302").
	ICEServers []string
	Log        *slog.Logger
}

// Server accepts WebRTC SDP offers on POST /rtc/offer and bridges each
// PeerConnection into live.Server via live.CallTransport.
type Server struct {
	liveSrv *live.Server
	cfg     Config
	log     *slog.Logger

	api     *webrtc.API
	udpConn *net.UDPConn
	tcpLn   net.Listener
	codecOK string
}

// NewServer initializes Pion's MediaEngine, SettingEngine (single-port UDP/TCP
// ICE mux + optional NAT 1:1 IP), and returns an HTTP-ready WebRTC Server.
func NewServer(liveSrv *live.Server, cfg Config) (*Server, error) {
	if cfg.Log == nil {
		cfg.Log = slog.Default()
	}
	probeCodec, err := NewDefaultCodec()
	if err != nil {
		return nil, fmt.Errorf("rtc: probe codec: %w", err)
	}
	codecMime := probeCodec.MimeType()
	codecRate := probeCodec.ClockRate()
	codecCh := probeCodec.Channels()
	probeCodec.Close()

	me := &webrtc.MediaEngine{}
	pt := webrtc.PayloadType(111)
	fmtp := "minptime=10;useinbandfec=1"
	if strings.EqualFold(codecMime, webrtc.MimeTypePCMU) {
		pt = 0
		fmtp = ""
	}
	if err := me.RegisterCodec(webrtc.RTPCodecParameters{
		RTPCodecCapability: webrtc.RTPCodecCapability{
			MimeType:    codecMime,
			ClockRate:   codecRate,
			Channels:    codecCh,
			SDPFmtpLine: fmtp,
		},
		PayloadType: pt,
	}, webrtc.RTPCodecTypeAudio); err != nil {
		return nil, fmt.Errorf("rtc: register codec %s: %w", codecMime, err)
	}

	se := webrtc.SettingEngine{}
	var udpConn *net.UDPConn
	var tcpLn net.Listener

	if cfg.Port > 0 {
		addr := fmt.Sprintf("0.0.0.0:%d", cfg.Port)
		uAddr, err := net.ResolveUDPAddr("udp4", addr)
		if err != nil {
			return nil, fmt.Errorf("rtc: resolve udp %s: %w", addr, err)
		}
		udpConn, err = net.ListenUDP("udp4", uAddr)
		if err != nil {
			return nil, fmt.Errorf("rtc: listen udp %s: %w", addr, err)
		}
		se.SetICEUDPMux(webrtc.NewICEUDPMux(nil, udpConn))

		tcpLn, err = net.Listen("tcp4", addr)
		if err != nil {
			_ = udpConn.Close()
			return nil, fmt.Errorf("rtc: listen tcp %s: %w", addr, err)
		}
		se.SetICETCPMux(webrtc.NewICETCPMux(nil, tcpLn, 8))
		se.SetNetworkTypes([]webrtc.NetworkType{
			webrtc.NetworkTypeUDP4,
			webrtc.NetworkTypeTCP4,
		})
	}

	if ip := strings.TrimSpace(cfg.NAT1To1IP); ip != "" {
		se.SetNAT1To1IPs([]string{ip}, webrtc.ICECandidateTypeHost)
	}

	api := webrtc.NewAPI(
		webrtc.WithMediaEngine(me),
		webrtc.WithSettingEngine(se),
	)
	return &Server{
		liveSrv: liveSrv,
		cfg:     cfg,
		log:     cfg.Log,
		api:     api,
		udpConn: udpConn,
		tcpLn:   tcpLn,
		codecOK: codecMime,
	}, nil
}

// CodecMimeType returns the active WebRTC audio codec ("audio/opus" or "audio/PCMU").
func (s *Server) CodecMimeType() string { return s.codecOK }

// Close shuts down ICE UDP/TCP mux listeners.
func (s *Server) Close() {
	if s.udpConn != nil {
		_ = s.udpConn.Close()
	}
	if s.tcpLn != nil {
		_ = s.tcpLn.Close()
	}
}

type offerPayload struct {
	SDP  string `json:"sdp"`
	Type string `json:"type"`
}

type answerPayload struct {
	SDP       string `json:"sdp"`
	Type      string `json:"type"`
	Codec     string `json:"codec"`
	Transport string `json:"transport"`
}

// ServeOffer handles POST /rtc/offer?lang=...&token=... using non-trickle SDP
// exchange (WHIP-style) so the browser completes signaling in one round-trip.
func (s *Server) ServeOffer(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	if !s.liveSrv.AuthorizeRequest(r) {
		http.Error(w, "unauthorized", http.StatusUnauthorized)
		return
	}
	release, ok := s.liveSrv.TryAcquireCall()
	if !ok {
		http.Error(w, "too many concurrent calls", http.StatusServiceUnavailable)
		return
	}

	var req offerPayload
	if err := json.NewDecoder(io.LimitReader(r.Body, 128<<10)).Decode(&req); err != nil || strings.TrimSpace(req.SDP) == "" {
		release()
		http.Error(w, "invalid SDP offer", http.StatusBadRequest)
		return
	}
	lang := s.liveSrv.ResolveLanguage(r)

	codec, err := NewDefaultCodec()
	if err != nil {
		release()
		http.Error(w, "audio codec unavailable", http.StatusInternalServerError)
		return
	}

	pcCfg := webrtc.Configuration{}
	if len(s.cfg.ICEServers) > 0 {
		pcCfg.ICEServers = []webrtc.ICEServer{{URLs: s.cfg.ICEServers}}
	}
	pc, err := s.api.NewPeerConnection(pcCfg)
	if err != nil {
		codec.Close()
		release()
		http.Error(w, "webrtc peer init failed", http.StatusInternalServerError)
		return
	}

	outTrack, err := webrtc.NewTrackLocalStaticSample(
		webrtc.RTPCodecCapability{
			MimeType:  codec.MimeType(),
			ClockRate: codec.ClockRate(),
			Channels:  codec.Channels(),
		},
		"audio", "voxflow",
	)
	if err != nil {
		_ = pc.Close()
		codec.Close()
		release()
		http.Error(w, "webrtc audio track init failed", http.StatusInternalServerError)
		return
	}
	rtpSender, err := pc.AddTrack(outTrack)
	if err != nil {
		_ = pc.Close()
		codec.Close()
		release()
		http.Error(w, "webrtc add track failed", http.StatusInternalServerError)
		return
	}
	go func() {
		buf := make([]byte, 1500)
		for {
			if _, _, err := rtpSender.Read(buf); err != nil {
				return
			}
		}
	}()

	tr := newRTCTransport(pc, outTrack, codec, r.RemoteAddr, s.log)

	offer := webrtc.SessionDescription{
		Type: webrtc.SDPTypeOffer,
		SDP:  req.SDP,
	}
	if err := pc.SetRemoteDescription(offer); err != nil {
		tr.Close()
		release()
		http.Error(w, "invalid remote SDP: "+err.Error(), http.StatusBadRequest)
		return
	}
	answer, err := pc.CreateAnswer(nil)
	if err != nil {
		tr.Close()
		release()
		http.Error(w, "create SDP answer failed: "+err.Error(), http.StatusInternalServerError)
		return
	}
	gatherComplete := webrtc.GatheringCompletePromise(pc)
	if err := pc.SetLocalDescription(answer); err != nil {
		tr.Close()
		release()
		http.Error(w, "set local SDP failed: "+err.Error(), http.StatusInternalServerError)
		return
	}
	select {
	case <-gatherComplete:
	case <-time.After(5 * time.Second):
	case <-r.Context().Done():
		tr.Close()
		release()
		return
	}

	localDesc := pc.LocalDescription()
	if localDesc == nil {
		tr.Close()
		release()
		http.Error(w, "local SDP unavailable", http.StatusInternalServerError)
		return
	}

	go func() {
		defer release()
		s.liveSrv.RunTransportCall(tr, lang)
	}()

	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(answerPayload{
		SDP:       localDesc.SDP,
		Type:      localDesc.Type.String(),
		Codec:     codec.MimeType(),
		Transport: "webrtc",
	})
}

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

	pc.OnConnectionStateChange(func(st webrtc.PeerConnectionState) {
		switch st {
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
		go tr.readRemoteTrack(remoteTrack)
	})

	go tr.writeAudioLoop()
	return tr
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
		close(tr.doneCh)
		tr.dcMu.Lock()
		tr.dcOpen = false
		tr.dc = nil
		tr.dcMu.Unlock()
		_ = tr.pc.Close()
		tr.codec.Close()
	})
}
