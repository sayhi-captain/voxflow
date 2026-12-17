// Package web embeds the browser test client.
package web

import "embed"

//go:embed index.html mic-worklet.js
var FS embed.FS
