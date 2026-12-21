package rtc

import (
	"log/slog"
	"testing"
	"time"

	"github.com/pion/webrtc/v4"
)

func newTestRTCTransport(grace time.Duration) *rtcTransport {
	return &rtcTransport{
		remote:          "127.0.0.1:12345",
		log:             slog.Default(),
		disconnectGrace: grace,
		inAudioCh:       make(chan []int16, 4),
		inCtrlCh:        make(chan []byte, 4),
		outAudioCh:      make(chan []int16, 4),
		doneCh:          make(chan struct{}),
	}
}

func TestRTCTransportTransientDisconnectRecovers(t *testing.T) {
	tr := newTestRTCTransport(80 * time.Millisecond)
	defer tr.Close()

	tr.handleConnectionState(webrtc.PeerConnectionStateConnected)
	tr.handleConnectionState(webrtc.PeerConnectionStateDisconnected)

	// Must not close immediately on transient Disconnected.
	select {
	case <-tr.doneCh:
		t.Fatal("transport closed immediately on transient Disconnected")
	case <-time.After(25 * time.Millisecond):
	}

	// Reconnecting cancels the disconnect grace timer.
	tr.handleConnectionState(webrtc.PeerConnectionStateConnected)

	select {
	case <-tr.doneCh:
		t.Fatal("transport closed after recovering to Connected")
	case <-time.After(110 * time.Millisecond):
	}
}

func TestRTCTransportSustainedDisconnectClosesAfterGrace(t *testing.T) {
	tr := newTestRTCTransport(40 * time.Millisecond)
	defer tr.Close()

	tr.handleConnectionState(webrtc.PeerConnectionStateConnected)
	tr.handleConnectionState(webrtc.PeerConnectionStateDisconnected)

	select {
	case <-tr.doneCh:
	case <-time.After(300 * time.Millisecond):
		t.Fatal("expected transport to close after disconnect grace window")
	}
}

func TestRTCTransportClosedClosesImmediately(t *testing.T) {
	tr := newTestRTCTransport(5 * time.Second)
	defer tr.Close()

	tr.handleConnectionState(webrtc.PeerConnectionStateClosed)

	select {
	case <-tr.doneCh:
	case <-time.After(100 * time.Millisecond):
		t.Fatal("expected PeerConnectionStateClosed to close transport immediately")
	}
}

func TestRTCTransportClosePreventsLateDisconnectTimer(t *testing.T) {
	tr := newTestRTCTransport(50 * time.Millisecond)
	tr.Close()

	tr.handleConnectionState(webrtc.PeerConnectionStateDisconnected)

	tr.stateMu.Lock()
	timer := tr.disconnectTimer
	tr.stateMu.Unlock()
	if timer != nil {
		t.Fatal("expected no disconnect timer to be armed after Close()")
	}
}

func TestRTCTransportDisconnectRecoveryIncrementsSeq(t *testing.T) {
	tr := newTestRTCTransport(30 * time.Millisecond)
	defer tr.Close()

	tr.handleConnectionState(webrtc.PeerConnectionStateConnected)
	tr.handleConnectionState(webrtc.PeerConnectionStateDisconnected)

	tr.stateMu.Lock()
	seq1 := tr.disconnectSeq
	tr.stateMu.Unlock()

	// Recover to Connected -> cancels timer and bumps disconnectSeq so any
	// concurrently firing callback from seq1 is treated as stale.
	tr.handleConnectionState(webrtc.PeerConnectionStateConnected)

	tr.stateMu.Lock()
	seq2 := tr.disconnectSeq
	tr.stateMu.Unlock()
	if seq2 <= seq1 {
		t.Fatalf("disconnectSeq did not advance on recovery: seq1=%d seq2=%d", seq1, seq2)
	}

	// Second disconnect after recovery must still arm a fresh timer and close if sustained.
	tr.handleConnectionState(webrtc.PeerConnectionStateDisconnected)
	select {
	case <-tr.doneCh:
	case <-time.After(300 * time.Millisecond):
		t.Fatal("expected transport to close after second sustained disconnect")
	}
}
