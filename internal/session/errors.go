package session

import "errors"

var (
	errEmptyReply = errors.New("llm returned no text")
	errNoAudio    = errors.New("tts finished without producing audio")
)
