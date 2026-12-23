//go:build webrtc_opus

package rtc

/*
#cgo pkg-config: opus
#include <opus.h>

static int voxflow_opus_set_voip_opts(OpusEncoder *enc) {
	int err = 0;
	if ((err = opus_encoder_ctl(enc, OPUS_SET_BITRATE(24000))) != OPUS_OK) return err;
	if ((err = opus_encoder_ctl(enc, OPUS_SET_SIGNAL(OPUS_SIGNAL_VOICE))) != OPUS_OK) return err;
	if ((err = opus_encoder_ctl(enc, OPUS_SET_INBAND_FEC(1))) != OPUS_OK) return err;
	if ((err = opus_encoder_ctl(enc, OPUS_SET_COMPLEXITY(5))) != OPUS_OK) return err;
	return OPUS_OK;
}
*/
import "C"

import (
	"fmt"
	"sync"
	"unsafe"
)

// OpusCodec wraps libopus directly via CGO at 16 kHz mono VoIP.
// RFC 7587 mandates SDP clock rate 48000 / 2 channels for Opus RTP even when
// the local encoder/decoder operates natively at 16 kHz (320 samples / 20 ms).
type OpusCodec struct {
	encMu sync.Mutex
	decMu sync.Mutex
	enc   *C.OpusEncoder
	dec   *C.OpusDecoder
}

// NewDefaultCodec returns the libopus codec when built with -tags webrtc_opus.
func NewDefaultCodec() (AudioCodec, error) {
	return NewOpusCodec()
}

// NewOpusCodec creates a 16 kHz mono VoIP Opus encoder + decoder pair.
func NewOpusCodec() (*OpusCodec, error) {
	var encErr, decErr C.int
	enc := C.opus_encoder_create(C.opus_int32(InternalSampleRate), 1, C.OPUS_APPLICATION_VOIP, &encErr)
	if encErr != C.OPUS_OK || enc == nil {
		return nil, fmt.Errorf("opus: encoder create failed (code %d)", int(encErr))
	}
	if errCode := C.voxflow_opus_set_voip_opts(enc); errCode != C.OPUS_OK {
		C.opus_encoder_destroy(enc)
		return nil, fmt.Errorf("opus: encoder ctl failed (code %d)", int(errCode))
	}
	dec := C.opus_decoder_create(C.opus_int32(InternalSampleRate), 1, &decErr)
	if decErr != C.OPUS_OK || dec == nil {
		C.opus_encoder_destroy(enc)
		return nil, fmt.Errorf("opus: decoder create failed (code %d)", int(decErr))
	}
	return &OpusCodec{enc: enc, dec: dec}, nil
}

// MimeType implements AudioCodec.
func (*OpusCodec) MimeType() string { return "audio/opus" }

// ClockRate implements AudioCodec.
func (*OpusCodec) ClockRate() uint32 { return 48000 }

// Channels implements AudioCodec.
func (*OpusCodec) Channels() uint16 { return 2 }

// Encode implements AudioCodec.
func (o *OpusCodec) Encode(pcm16k []int16, dst []byte) (int, error) {
	o.encMu.Lock()
	defer o.encMu.Unlock()
	if o.enc == nil {
		return 0, fmt.Errorf("opus: encoder closed")
	}
	if len(pcm16k) == 0 || len(dst) == 0 {
		return 0, fmt.Errorf("opus: empty encode buffer")
	}
	n := C.opus_encode(
		o.enc,
		(*C.opus_int16)(unsafe.Pointer(&pcm16k[0])),
		C.int(len(pcm16k)),
		(*C.uchar)(unsafe.Pointer(&dst[0])),
		C.opus_int32(len(dst)),
	)
	if n < 0 {
		return 0, fmt.Errorf("opus: encode error %d", int(n))
	}
	return int(n), nil
}

// Decode implements AudioCodec.
func (o *OpusCodec) Decode(payload []byte, dst []int16) (int, error) {
	o.decMu.Lock()
	defer o.decMu.Unlock()
	if o.dec == nil {
		return 0, fmt.Errorf("opus: decoder closed")
	}
	if len(dst) == 0 {
		return 0, fmt.Errorf("opus: empty decode buffer")
	}
	var dataPtr *C.uchar
	if len(payload) > 0 {
		dataPtr = (*C.uchar)(unsafe.Pointer(&payload[0]))
	}
	n := C.opus_decode(
		o.dec,
		dataPtr,
		C.opus_int32(len(payload)),
		(*C.opus_int16)(unsafe.Pointer(&dst[0])),
		C.int(len(dst)),
		0,
	)
	if n < 0 {
		return 0, fmt.Errorf("opus: decode error %d", int(n))
	}
	return int(n), nil
}

// Close implements AudioCodec.
func (o *OpusCodec) Close() {
	o.encMu.Lock()
	if o.enc != nil {
		C.opus_encoder_destroy(o.enc)
		o.enc = nil
	}
	o.encMu.Unlock()

	o.decMu.Lock()
	if o.dec != nil {
		C.opus_decoder_destroy(o.dec)
		o.dec = nil
	}
	o.decMu.Unlock()
}
