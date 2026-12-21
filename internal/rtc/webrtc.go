package rtc

import (
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"strings"
	"time"

	"github.com/pion/webrtc/v4"

	"github.com/sayhi-captain/voxflow/internal/live"
)

// Config configures the Pion WebRTC server endpoint.
type Config struct {
	// Port is the single UDP + TCP port used for ICE multiplexing (default 8081).
	// Set to 0 to let the OS assign ephemeral ports.
	Port int
	// NAT1To1IP advertises a fixed host candidate IP (e.g. "127.0.0.1" for
	// Docker Desktop on macOS or the public server IP in production).
	NAT1To1IP string
	// ICEServers lists optional STUN/TURN URLs (e.g. "stun:stun.l.google.com:19302", "turn:turn.example.com:3478").
	ICEServers []string
	// TURNUsername and TURNCredential supply optional password credentials for
	// turn:/turns: entries in ICEServers.
	TURNUsername   string
	TURNCredential string
	Log            *slog.Logger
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
	if !s.liveSrv.CheckOrigin(r) {
		http.Error(w, "origin not allowed", http.StatusForbidden)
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

	pcCfg := webrtc.Configuration{
		ICEServers: buildICEServers(s.cfg.ICEServers, s.cfg.TURNUsername, s.cfg.TURNCredential),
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

// buildICEServers constructs Pion ICE server entries from raw URLs and optional
// TURN credentials. STUN URLs are grouped separately without credentials, while
// turn:/turns: URLs carry Username and password Credential when configured.
func buildICEServers(urls []string, username, credential string) []webrtc.ICEServer {
	if len(urls) == 0 {
		return nil
	}
	if username == "" && credential == "" {
		return []webrtc.ICEServer{{URLs: append([]string(nil), urls...)}}
	}
	var stunURLs, turnURLs []string
	for _, raw := range urls {
		u := strings.TrimSpace(raw)
		if u == "" {
			continue
		}
		low := strings.ToLower(u)
		if strings.HasPrefix(low, "turn:") || strings.HasPrefix(low, "turns:") {
			turnURLs = append(turnURLs, u)
		} else {
			stunURLs = append(stunURLs, u)
		}
	}
	var out []webrtc.ICEServer
	if len(stunURLs) > 0 {
		out = append(out, webrtc.ICEServer{URLs: stunURLs})
	}
	if len(turnURLs) > 0 {
		out = append(out, webrtc.ICEServer{
			URLs:           turnURLs,
			Username:       username,
			Credential:     credential,
			CredentialType: webrtc.ICECredentialTypePassword,
		})
	}
	return out
}
