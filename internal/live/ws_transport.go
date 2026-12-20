package live

import (
	"context"
	"encoding/binary"
	"sync"
	"sync/atomic"
	"time"

	"github.com/sayhi-captain/voxflow/internal/session"
	"github.com/sayhi-captain/voxflow/internal/ws"
)

// wsReadIdle is the longest a call may stay silent on the socket.
const wsReadIdle = 15 * time.Second

// outbound is one queued write; all socket writes go through a single writer
// goroutine so a slow client can never block the shared pacer or the session.
type outbound struct {
	binary bool
	data   []byte
}

// wsTransport is the WebSocket CallTransport: PCM16LE binary frames plus JSON
// text control messages.
type wsTransport struct {
	conn    *ws.Conn
	out     chan outbound
	dropped atomic.Uint64

	done      chan struct{}
	wg        sync.WaitGroup
	closeOnce sync.Once
	writeErr  atomic.Pointer[error]
}

var _ CallTransport = (*wsTransport)(nil)

func newWSTransport(conn *ws.Conn) *wsTransport {
	t := &wsTransport{conn: conn, out: make(chan outbound, 512), done: make(chan struct{})}
	t.wg.Add(1)
	go t.writer()
	return t
}

func (t *wsTransport) writer() {
	defer t.wg.Done()
	for {
		select {
		case m := <-t.out:
			var err error
			if m.binary {
				err = t.conn.WriteBinary(m.data)
			} else {
				err = t.conn.WriteText(string(m.data))
			}
			if err != nil {
				t.writeErr.Store(&err)
				_ = t.conn.SetReadDeadline(time.Unix(1, 0)) // unblock ReadLoop
				return
			}
		case <-t.done:
			return
		}
	}
}

func (t *wsTransport) enqueue(m outbound) {
	select {
	case t.out <- m:
	default:
		t.dropped.Add(1)
	}
}

func (t *wsTransport) RemoteAddr() string    { return t.conn.RemoteAddr().String() }
func (t *wsTransport) TransportName() string { return "websocket" }
func (t *wsTransport) Dropped() uint64       { return t.dropped.Load() }

func (t *wsTransport) SendJSON(data []byte) { t.enqueue(outbound{data: data}) }

func (t *wsTransport) SendAudio(frame []int16) {
	b := make([]byte, 2*len(frame))
	for i, v := range frame {
		binary.LittleEndian.PutUint16(b[2*i:], uint16(v))
	}
	t.enqueue(outbound{binary: true, data: b})
}

// Duck/resume/flush reach the browser as playout_control JSON from the session.
func (t *wsTransport) OnPlayoutControl(session.PlayoutControl) {}
func (t *wsTransport) OnNewGeneration(uint64)                  {}

func (t *wsTransport) ReadLoop(ctx context.Context, onAudio func([]int16) error, onControl func([]byte) bool) error {
	// Unblock ReadMessage when the call's context ends (timeout or write failure).
	stop := context.AfterFunc(ctx, func() { _ = t.conn.SetReadDeadline(time.Unix(1, 0)) })
	defer stop()
	var samples []int16
	for {
		_ = t.conn.SetReadDeadline(time.Now().Add(wsReadIdle))
		op, data, err := t.conn.ReadMessage()
		if err != nil {
			if ctx.Err() != nil {
				return ctx.Err()
			}
			if we := t.writeErr.Load(); we != nil {
				return *we
			}
			return err
		}
		switch op {
		case ws.OpBinary:
			if len(data) == 0 || len(data)%2 != 0 {
				continue
			}
			n := len(data) / 2
			if cap(samples) < n {
				samples = make([]int16, n)
			}
			samples = samples[:n]
			for i := range samples {
				samples[i] = int16(binary.LittleEndian.Uint16(data[2*i:]))
			}
			if err := onAudio(samples); err != nil {
				return err
			}
		case ws.OpText:
			if onControl(data) {
				return nil
			}
		}
	}
}

func (t *wsTransport) Close() {
	t.closeOnce.Do(func() {
		close(t.done)
		t.wg.Wait()
		_ = t.conn.Close()
	})
}
