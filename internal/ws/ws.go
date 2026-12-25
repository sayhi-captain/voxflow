// Package ws is a small, dependency-free RFC 6455 WebSocket implementation:
// a server-side Accept (net/http Hijack) and a client Dial, with framing,
// masking, fragmentation, ping/pong and the close handshake.
//
// It exists because the build environment cannot fetch third-party modules.
// It is deliberately minimal (no extensions, no compression, no proxy
// support) and can be swapped for a library behind the same few methods.
package ws

import (
	"bufio"
	"context"
	"crypto/rand"
	"crypto/sha1"
	"crypto/tls"
	"encoding/base64"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"time"
	"unicode/utf8"
)

// Opcodes.
const (
	OpContinuation = 0x0
	OpText         = 0x1
	OpBinary       = 0x2
	OpClose        = 0x8
	OpPing         = 0x9
	OpPong         = 0xA
)

// Close codes used here.
const (
	CloseNormal       = 1000
	CloseProtocol     = 1002
	CloseInvalidData  = 1007
	CloseTooBig       = 1009
	CloseInternalFail = 1011
)

const guid = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

// DefaultMaxMessage bounds a single reassembled message.
const DefaultMaxMessage = 1 << 20

// CloseError is returned by ReadMessage when the peer closes the connection.
type CloseError struct {
	Code int
	Text string
}

func (e *CloseError) Error() string { return fmt.Sprintf("websocket closed: %d %s", e.Code, e.Text) }

// AcceptKey computes Sec-WebSocket-Accept for a client key.
func AcceptKey(key string) string {
	h := sha1.Sum([]byte(key + guid))
	return base64.StdEncoding.EncodeToString(h[:])
}

// Conn is a WebSocket connection. ReadMessage must be called from a single
// goroutine; writes are serialized internally and safe from many.
type Conn struct {
	c      net.Conn
	br     *bufio.Reader
	client bool

	// MaxMessage bounds one message; larger ones close with 1009.
	MaxMessage int64

	wmu       sync.Mutex
	closeSent bool
	onPong    func()
}

func newConn(c net.Conn, br *bufio.Reader, client bool) *Conn {
	return &Conn{c: c, br: br, client: client, MaxMessage: DefaultMaxMessage}
}

// SetPongHandler registers an optional callback invoked whenever ReadMessage
// receives an RFC 6455 Pong control frame.
func (c *Conn) SetPongHandler(fn func()) {
	c.wmu.Lock()
	c.onPong = fn
	c.wmu.Unlock()
}

// RemoteAddr returns the peer address.
func (c *Conn) RemoteAddr() net.Addr { return c.c.RemoteAddr() }

// SetReadDeadline sets the underlying read deadline.
func (c *Conn) SetReadDeadline(t time.Time) error { return c.c.SetReadDeadline(t) }

// ---- server ----------------------------------------------------------------

// Upgrader configures Accept.
type Upgrader struct {
	// CheckOrigin decides whether a browser Origin may connect. Nil means
	// same-origin only (Origin host must equal the request Host); requests
	// without an Origin header (non-browser clients) are allowed.
	CheckOrigin func(r *http.Request) bool
	MaxMessage  int64
}

func sameOrigin(r *http.Request) bool {
	o := r.Header.Get("Origin")
	if o == "" {
		return true
	}
	u, err := url.Parse(o)
	return err == nil && strings.EqualFold(u.Host, r.Host)
}

func headerHas(h http.Header, name, token string) bool {
	for _, v := range h.Values(name) {
		for _, p := range strings.Split(v, ",") {
			if strings.EqualFold(strings.TrimSpace(p), token) {
				return true
			}
		}
	}
	return false
}

// Accept upgrades an HTTP request. On failure it writes an HTTP error and
// returns it.
func (u *Upgrader) Accept(w http.ResponseWriter, r *http.Request) (*Conn, error) {
	fail := func(code int, msg string) (*Conn, error) {
		http.Error(w, msg, code)
		return nil, errors.New("ws: " + msg)
	}
	if r.Method != http.MethodGet {
		return fail(http.StatusMethodNotAllowed, "method not allowed")
	}
	if !headerHas(r.Header, "Connection", "upgrade") || !headerHas(r.Header, "Upgrade", "websocket") {
		return fail(http.StatusBadRequest, "not a websocket upgrade")
	}
	if r.Header.Get("Sec-WebSocket-Version") != "13" {
		w.Header().Set("Sec-WebSocket-Version", "13")
		return fail(http.StatusBadRequest, "unsupported websocket version")
	}
	key := r.Header.Get("Sec-WebSocket-Key")
	if kb, err := base64.StdEncoding.DecodeString(key); err != nil || len(kb) != 16 {
		return fail(http.StatusBadRequest, "bad Sec-WebSocket-Key")
	}
	check := u.CheckOrigin
	if check == nil {
		check = sameOrigin
	}
	if !check(r) {
		return fail(http.StatusForbidden, "origin not allowed")
	}
	hj, ok := w.(http.Hijacker)
	if !ok {
		return fail(http.StatusInternalServerError, "hijack unsupported")
	}
	nc, rw, err := hj.Hijack()
	if err != nil {
		return nil, err
	}
	resp := "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: " +
		AcceptKey(key) + "\r\n\r\n"
	if _, err := nc.Write([]byte(resp)); err != nil {
		_ = nc.Close()
		return nil, err
	}
	c := newConn(nc, rw.Reader, false)
	if u.MaxMessage > 0 {
		c.MaxMessage = u.MaxMessage
	}
	return c, nil
}

// ---- client ----------------------------------------------------------------

// Dial opens a client connection to a ws:// or wss:// URL with extra request
// headers (for example Authorization). It does not use HTTP proxies.
func Dial(ctx context.Context, rawURL string, header http.Header) (*Conn, error) {
	u, err := url.Parse(rawURL)
	if err != nil {
		return nil, err
	}
	var useTLS bool
	switch u.Scheme {
	case "ws":
	case "wss":
		useTLS = true
	default:
		return nil, fmt.Errorf("ws: unsupported scheme %q", u.Scheme)
	}
	host := u.Host
	if u.Port() == "" {
		if useTLS {
			host = net.JoinHostPort(u.Hostname(), "443")
		} else {
			host = net.JoinHostPort(u.Hostname(), "80")
		}
	}
	var d net.Dialer
	nc, err := d.DialContext(ctx, "tcp", host)
	if err != nil {
		return nil, err
	}
	if useTLS {
		tc := tls.Client(nc, &tls.Config{ServerName: u.Hostname(), MinVersion: tls.VersionTLS12})
		if err := tc.HandshakeContext(ctx); err != nil {
			_ = nc.Close()
			return nil, err
		}
		nc = tc
	}
	if dl, ok := ctx.Deadline(); ok {
		_ = nc.SetDeadline(dl)
	}

	kb := make([]byte, 16)
	if _, err := rand.Read(kb); err != nil {
		_ = nc.Close()
		return nil, err
	}
	key := base64.StdEncoding.EncodeToString(kb)

	req := &http.Request{Method: http.MethodGet, URL: u, Host: u.Host, Header: http.Header{}}
	for k, vs := range header {
		for _, v := range vs {
			req.Header.Add(k, v)
		}
	}
	req.Header.Set("Upgrade", "websocket")
	req.Header.Set("Connection", "Upgrade")
	req.Header.Set("Sec-WebSocket-Key", key)
	req.Header.Set("Sec-WebSocket-Version", "13")
	if err := req.Write(nc); err != nil {
		_ = nc.Close()
		return nil, err
	}
	br := bufio.NewReader(nc)
	resp, err := http.ReadResponse(br, req)
	if err != nil {
		_ = nc.Close()
		return nil, err
	}
	if resp.StatusCode != http.StatusSwitchingProtocols {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
		_ = resp.Body.Close()
		_ = nc.Close()
		return nil, fmt.Errorf("ws: handshake failed: %s: %s", resp.Status, strings.TrimSpace(string(body)))
	}
	if resp.Header.Get("Sec-WebSocket-Accept") != AcceptKey(key) {
		_ = nc.Close()
		return nil, errors.New("ws: bad Sec-WebSocket-Accept")
	}
	_ = nc.SetDeadline(time.Time{})
	return newConn(nc, br, true), nil
}

// ---- framing ---------------------------------------------------------------

func (c *Conn) writeFrame(fin bool, op byte, payload []byte) error {
	c.wmu.Lock()
	defer c.wmu.Unlock()
	return c.writeFrameLocked(fin, op, payload)
}

func (c *Conn) writeFrameLocked(fin bool, op byte, payload []byte) error {
	if c.closeSent && op != OpClose {
		return net.ErrClosed
	}
	var hdr [14]byte
	b0 := op
	if fin {
		b0 |= 0x80
	}
	hdr[0] = b0
	n := 2
	var maskBit byte
	if c.client {
		maskBit = 0x80
	}
	switch l := len(payload); {
	case l <= 125:
		hdr[1] = maskBit | byte(l)
	case l <= 0xFFFF:
		hdr[1] = maskBit | 126
		binary.BigEndian.PutUint16(hdr[2:], uint16(l))
		n = 4
	default:
		hdr[1] = maskBit | 127
		binary.BigEndian.PutUint64(hdr[2:], uint64(l))
		n = 10
	}
	// One Write per frame: avoids two syscalls/packets for every 20 ms audio
	// frame and keeps control frames atomic on the wire.
	buf := make([]byte, 0, n+4+len(payload))
	if c.client {
		var mk [4]byte
		if _, err := rand.Read(mk[:]); err != nil {
			return err
		}
		buf = append(buf, hdr[:n]...)
		buf = append(buf, mk[:]...)
		for i, v := range payload {
			buf = append(buf, v^mk[i%4])
		}
	} else {
		buf = append(buf, hdr[:n]...)
		buf = append(buf, payload...)
	}
	_, err := c.c.Write(buf)
	return err
}

// WriteText sends a text message.
func (c *Conn) WriteText(s string) error { return c.writeFrame(true, OpText, []byte(s)) }

// WriteBinary sends a binary message.
func (c *Conn) WriteBinary(b []byte) error { return c.writeFrame(true, OpBinary, b) }

// WritePing sends a ping.
func (c *Conn) WritePing(b []byte) error { return c.writeFrame(true, OpPing, b) }

// Close sends a close frame (best effort) and closes the connection.
func (c *Conn) Close() error { return c.CloseWith(CloseNormal, "") }

// CloseWith sends a close frame with code/reason and closes the connection.
func (c *Conn) CloseWith(code int, reason string) error {
	c.wmu.Lock()
	if !c.closeSent {
		p := make([]byte, 2, 2+len(reason))
		binary.BigEndian.PutUint16(p, uint16(code))
		if len(reason) > 123 {
			reason = reason[:123]
		}
		p = append(p, reason...)
		_ = c.c.SetWriteDeadline(time.Now().Add(time.Second))
		_ = c.writeFrameLocked(true, OpClose, p)
		c.closeSent = true
	}
	c.wmu.Unlock()
	return c.c.Close()
}

type frame struct {
	fin     bool
	op      byte
	payload []byte
}

func (c *Conn) readFrame() (frame, error) {
	var h [2]byte
	if _, err := io.ReadFull(c.br, h[:]); err != nil {
		return frame{}, err
	}
	f := frame{fin: h[0]&0x80 != 0, op: h[0] & 0x0F}
	if h[0]&0x70 != 0 {
		return frame{}, c.protoErr("reserved bits set")
	}
	masked := h[1]&0x80 != 0
	if masked == c.client { // server needs masked, client needs unmasked
		return frame{}, c.protoErr("bad masking")
	}
	l := int64(h[1] & 0x7F)
	switch l {
	case 126:
		var e [2]byte
		if _, err := io.ReadFull(c.br, e[:]); err != nil {
			return frame{}, err
		}
		l = int64(binary.BigEndian.Uint16(e[:]))
	case 127:
		var e [8]byte
		if _, err := io.ReadFull(c.br, e[:]); err != nil {
			return frame{}, err
		}
		u := binary.BigEndian.Uint64(e[:])
		if u > 1<<62 {
			return frame{}, c.fail(CloseTooBig, "frame too large")
		}
		l = int64(u)
	}
	if f.op >= 0x8 && (!f.fin || l > 125) {
		return frame{}, c.protoErr("bad control frame")
	}
	if l > c.MaxMessage {
		return frame{}, c.fail(CloseTooBig, "message too large")
	}
	var mk [4]byte
	if masked {
		if _, err := io.ReadFull(c.br, mk[:]); err != nil {
			return frame{}, err
		}
	}
	f.payload = make([]byte, l)
	if _, err := io.ReadFull(c.br, f.payload); err != nil {
		return frame{}, err
	}
	if masked {
		for i := range f.payload {
			f.payload[i] ^= mk[i%4]
		}
	}
	return f, nil
}

func (c *Conn) protoErr(msg string) error { return c.fail(CloseProtocol, msg) }

func (c *Conn) fail(code int, msg string) error {
	_ = c.CloseWith(code, msg)
	return fmt.Errorf("ws: %s", msg)
}

// ReadMessage returns the next complete text or binary message. Pings are
// answered and pongs skipped internally. A peer close returns *CloseError.
func (c *Conn) ReadMessage() (op int, data []byte, err error) {
	var buf []byte
	msgOp := -1
	for {
		f, err := c.readFrame()
		if err != nil {
			return 0, nil, err
		}
		switch f.op {
		case OpPing:
			if err := c.writeFrame(true, OpPong, f.payload); err != nil {
				return 0, nil, err
			}
		case OpPong:
			c.wmu.Lock()
			fn := c.onPong
			c.wmu.Unlock()
			if fn != nil {
				fn()
			}
		case OpClose:
			ce := &CloseError{Code: 1005}
			if len(f.payload) >= 2 {
				ce.Code = int(binary.BigEndian.Uint16(f.payload))
				ce.Text = string(f.payload[2:])
			}
			_ = c.CloseWith(ce.Code, "")
			return 0, nil, ce
		case OpText, OpBinary:
			if msgOp != -1 {
				return 0, nil, c.protoErr("new message inside fragmented message")
			}
			msgOp = int(f.op)
			buf = f.payload
			if f.fin {
				return c.finish(msgOp, buf)
			}
		case OpContinuation:
			if msgOp == -1 {
				return 0, nil, c.protoErr("unexpected continuation")
			}
			if int64(len(buf)+len(f.payload)) > c.MaxMessage {
				return 0, nil, c.fail(CloseTooBig, "message too large")
			}
			buf = append(buf, f.payload...)
			if f.fin {
				return c.finish(msgOp, buf)
			}
		default:
			return 0, nil, c.protoErr("unknown opcode")
		}
	}
}

func (c *Conn) finish(op int, b []byte) (int, []byte, error) {
	if op == OpText && !utf8.Valid(b) {
		return 0, nil, c.fail(CloseInvalidData, "invalid utf-8")
	}
	return op, b, nil
}
