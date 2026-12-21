// Package web embeds the browser test client.
package web

import "embed"

//go:embed index.html app.css app.js waveform.js transport.js mic-worklet.js player-worklet.js pcm.js
var FS embed.FS
