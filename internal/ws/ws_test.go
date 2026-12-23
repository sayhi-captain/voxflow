package ws

import (
	"bytes"
	"context"
	"errors"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func TestAcceptKeyRFCVector(t *testing.T) {
	// RFC 6455 section 1.3.
	if got := AcceptKey("dGhlIHNhbXBsZSBub25jZQ=="); got != "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=" {
		t.Fatalf("accept = %s", got)
	}
}

// echoServer echoes every message until the peer closes.
func echoServer(t *testing.T, up *Upgrader) *httptest.Server {
	t.Helper()
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		c, err := up.Accept(w, r)
		if err != nil {
			return
		}
		defer func() { _ = c.Close() }()
		for {
			op, data, err := c.ReadMessage()
			if err != nil {
				return
			}
			if op == OpText {
				_ = c.WriteText(string(data))
			} else {
				_ = c.WriteBinary(data)
			}
		}
	}))
}

func wsURL(s *httptest.Server) string { return "ws" + strings.TrimPrefix(s.URL, "http") }

func TestEchoAcrossFrameSizes(t *testing.T) {
	srv := echoServer(t, &Upgrader{MaxMessage: 1 << 20})
	defer srv.Close()
	c, err := Dial(context.Background(), wsURL(srv), nil)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = c.Close() }()
	for _, n := range []int{0, 1, 125, 126, 127, 65535, 65536, 200000} {
		msg := bytes.Repeat([]byte{byte(n)}, n)
		if err := c.WriteBinary(msg); err != nil {
			t.Fatalf("n=%d write: %v", n, err)
		}
		op, got, err := c.ReadMessage()
		if err != nil || op != OpBinary || !bytes.Equal(got, msg) {
			t.Fatalf("n=%d: op=%d len=%d err=%v", n, op, len(got), err)
		}
	}
	if err := c.WriteText("héllo ✓"); err != nil {
		t.Fatal(err)
	}
	if op, got, err := c.ReadMessage(); err != nil || op != OpText || string(got) != "héllo ✓" {
		t.Fatalf("text echo: %d %q %v", op, got, err)
	}
}

func TestFragmentedMessageAndPing(t *testing.T) {
	srv := echoServer(t, &Upgrader{})
	defer srv.Close()
	c, err := Dial(context.Background(), wsURL(srv), nil)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = c.Close() }()
	// Three fragments with a ping in the middle; the server must reassemble
	// and answer the ping with a pong that ReadMessage skips.
	if err := c.writeFrame(false, OpText, []byte("foo")); err != nil {
		t.Fatal(err)
	}
	if err := c.WritePing([]byte("p")); err != nil {
		t.Fatal(err)
	}
	if err := c.writeFrame(false, OpContinuation, []byte("bar")); err != nil {
		t.Fatal(err)
	}
	if err := c.writeFrame(true, OpContinuation, []byte("baz")); err != nil {
		t.Fatal(err)
	}
	if op, got, err := c.ReadMessage(); err != nil || op != OpText || string(got) != "foobarbaz" {
		t.Fatalf("got %d %q %v", op, got, err)
	}
}

func TestCloseHandshakeSurfacesCloseError(t *testing.T) {
	gotCh := make(chan error, 1)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		c, err := (&Upgrader{}).Accept(w, r)
		if err != nil {
			return
		}
		_, _, err = c.ReadMessage()
		gotCh <- err
	}))
	defer srv.Close()
	c, err := Dial(context.Background(), wsURL(srv), nil)
	if err != nil {
		t.Fatal(err)
	}
	_ = c.CloseWith(CloseNormal, "bye")
	var ce *CloseError
	select {
	case err := <-gotCh:
		if !errors.As(err, &ce) || ce.Code != CloseNormal || ce.Text != "bye" {
			t.Fatalf("err = %v", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("server never saw close")
	}
}

func TestOversizedMessageIsRejected(t *testing.T) {
	srv := echoServer(t, &Upgrader{MaxMessage: 1000})
	defer srv.Close()
	c, err := Dial(context.Background(), wsURL(srv), nil)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = c.Close() }()
	_ = c.WriteBinary(make([]byte, 5000))
	_, _, err = c.ReadMessage()
	var ce *CloseError
	if !errors.As(err, &ce) || ce.Code != CloseTooBig {
		t.Fatalf("err = %v, want close 1009", err)
	}
}

func TestCrossOriginRejected(t *testing.T) {
	srv := echoServer(t, &Upgrader{})
	defer srv.Close()
	h := http.Header{}
	h.Set("Origin", "https://evil.example")
	_, err := Dial(context.Background(), wsURL(srv), h)
	if err == nil || !strings.Contains(err.Error(), "403") {
		t.Fatalf("err = %v, want 403", err)
	}
	// Same-origin (Origin host == Host) is accepted.
	h.Set("Origin", srv.URL)
	c, err := Dial(context.Background(), wsURL(srv), h)
	if err != nil {
		t.Fatalf("same origin rejected: %v", err)
	}
	_ = c.Close()
}

func TestServerRejectsUnmaskedClientFrame(t *testing.T) {
	srv := echoServer(t, &Upgrader{})
	defer srv.Close()
	nc, err := net.Dial("tcp", strings.TrimPrefix(srv.URL, "http://"))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = nc.Close() }()
	req := "GET / HTTP/1.1\r\nHost: x\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n" +
		"Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n"
	_, _ = nc.Write([]byte(req))
	buf := make([]byte, 4096)
	_ = nc.SetReadDeadline(time.Now().Add(2 * time.Second))
	n, _ := nc.Read(buf)
	if !strings.Contains(string(buf[:n]), "101 Switching Protocols") {
		t.Fatalf("no upgrade: %q", buf[:n])
	}
	_, _ = nc.Write([]byte{0x81, 0x02, 'h', 'i'}) // unmasked text frame: protocol violation
	n, err = io.ReadAtLeast(nc, buf, 4)
	if err != nil || buf[0] != 0x88 { // server answers with a close frame
		t.Fatalf("n=%d err=%v frame=% x", n, err, buf[:n])
	}
	if code := int(buf[2])<<8 | int(buf[3]); code != CloseProtocol {
		t.Fatalf("close code = %d, want 1002", code)
	}
	if _, err := io.ReadAll(nc); err != nil && !errors.Is(err, io.EOF) {
		_ = err
	}
}

func TestBadUpgradeRequestsGetHTTPErrors(t *testing.T) {
	srv := echoServer(t, &Upgrader{})
	defer srv.Close()
	resp, err := http.Get(srv.URL)
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("status = %d, want 400", resp.StatusCode)
	}
}

func TestDialRejectsBadScheme(t *testing.T) {
	if _, err := Dial(context.Background(), "http://x", nil); err == nil {
		t.Fatal("expected error")
	}
}
