package audio

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"os"
)

// ReadWAV decodes a PCM16 WAV (mono or stereo; stereo is averaged to mono)
// and returns the samples and the file's sample rate.
func ReadWAV(r io.Reader) ([]int16, int, error) {
	data, err := io.ReadAll(r)
	if err != nil {
		return nil, 0, err
	}
	if len(data) < 12 || string(data[0:4]) != "RIFF" || string(data[8:12]) != "WAVE" {
		return nil, 0, errors.New("wav: not a RIFF/WAVE file")
	}
	var (
		format, channels, bits uint16
		rate                   uint32
		pcm                    []byte
		haveFmt, haveData      bool
	)
	for off := 12; off+8 <= len(data); {
		id := string(data[off : off+4])
		sz := int(binary.LittleEndian.Uint32(data[off+4 : off+8]))
		body := off + 8
		end := body + sz
		if end > len(data) {
			end = len(data) // tolerate truncated final chunk
		}
		switch id {
		case "fmt ":
			if end-body < 16 {
				return nil, 0, errors.New("wav: short fmt chunk")
			}
			format = binary.LittleEndian.Uint16(data[body:])
			channels = binary.LittleEndian.Uint16(data[body+2:])
			rate = binary.LittleEndian.Uint32(data[body+4:])
			bits = binary.LittleEndian.Uint16(data[body+14:])
			haveFmt = true
		case "data":
			pcm = data[body:end]
			haveData = true
		}
		off = body + sz + sz%2 // chunks are word aligned
	}
	if !haveFmt || !haveData {
		return nil, 0, errors.New("wav: missing fmt or data chunk")
	}
	if format != 1 || bits != 16 {
		return nil, 0, fmt.Errorf("wav: only PCM16 supported (format=%d bits=%d)", format, bits)
	}
	if channels != 1 && channels != 2 {
		return nil, 0, fmt.Errorf("wav: unsupported channel count %d", channels)
	}
	frames := len(pcm) / (2 * int(channels))
	out := make([]int16, frames)
	for i := 0; i < frames; i++ {
		if channels == 1 {
			out[i] = int16(binary.LittleEndian.Uint16(pcm[2*i:]))
		} else {
			l := int32(int16(binary.LittleEndian.Uint16(pcm[4*i:])))
			rr := int32(int16(binary.LittleEndian.Uint16(pcm[4*i+2:])))
			out[i] = int16((l + rr) / 2)
		}
	}
	return out, int(rate), nil
}

// LoadWAV16k reads a WAV file and requires the kernel's 16 kHz rate.
// Ingress resampling (8 kHz telephony, 48 kHz Opus) is not part of Phase 0;
// callers must convert beforehand so models never see a silently wrong rate.
func LoadWAV16k(path string) ([]int16, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer func() { _ = f.Close() }()
	pcm, rate, err := ReadWAV(f)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	if rate != SampleRate {
		return nil, fmt.Errorf("%s: sample rate %d Hz, want %d Hz (resample at ingress)", path, rate, SampleRate)
	}
	return pcm, nil
}

// WriteWAV encodes mono PCM16 samples.
func WriteWAV(w io.Writer, pcm []int16, rate int) error {
	dataLen := len(pcm) * 2
	hdr := make([]byte, 44)
	copy(hdr[0:], "RIFF")
	binary.LittleEndian.PutUint32(hdr[4:], uint32(36+dataLen))
	copy(hdr[8:], "WAVEfmt ")
	binary.LittleEndian.PutUint32(hdr[16:], 16)
	binary.LittleEndian.PutUint16(hdr[20:], 1) // PCM
	binary.LittleEndian.PutUint16(hdr[22:], 1) // mono
	binary.LittleEndian.PutUint32(hdr[24:], uint32(rate))
	binary.LittleEndian.PutUint32(hdr[28:], uint32(rate*2))
	binary.LittleEndian.PutUint16(hdr[32:], 2)
	binary.LittleEndian.PutUint16(hdr[34:], 16)
	copy(hdr[36:], "data")
	binary.LittleEndian.PutUint32(hdr[40:], uint32(dataLen))
	if _, err := w.Write(hdr); err != nil {
		return err
	}
	body := make([]byte, dataLen)
	for i, s := range pcm {
		binary.LittleEndian.PutUint16(body[2*i:], uint16(s))
	}
	_, err := w.Write(body)
	return err
}

// SaveWAV writes mono PCM16 samples to path.
func SaveWAV(path string, pcm []int16, rate int) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	if err := WriteWAV(f, pcm, rate); err != nil {
		_ = f.Close()
		return err
	}
	return f.Close()
}
