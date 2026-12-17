// Package web embeds the browser test client.
package web

import "embed"

//go:embed index.html mic-worklet.js player-worklet.js pcm.js
var FS embed.FS
