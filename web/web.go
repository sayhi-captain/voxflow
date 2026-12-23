// Package web embeds the browser test client.
package web

import "embed"

//go:embed index.html app.css app.js arch-graph.js inspector.js i18n.js waveform.js transport.js mic-worklet.js player-worklet.js pcm.js
var FS embed.FS
