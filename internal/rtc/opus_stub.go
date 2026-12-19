//go:build !webrtc_opus

package rtc

// NewDefaultCodec falls back to pure-Go G.711 u-law (PCMU) when built without
// -tags webrtc_opus (e.g. CGO_ENABLED=0 builds).
func NewDefaultCodec() (AudioCodec, error) {
	return NewPCMUCodec(), nil
}
