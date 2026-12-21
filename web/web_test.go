package web

import (
	"regexp"
	"testing"
)

// Every asset the page or its scripts load must be embedded, or the browser
// client breaks silently (404 on an ES module or AudioWorklet only shows up in the console).
func TestReferencedAssetsAreEmbedded(t *testing.T) {
	sources := []string{"index.html", "app.js", "transport.js", "waveform.js"}
	re := regexp.MustCompile(`(?:src="|href="|addModule\("|from "\./)([\w.-]+\.(?:js|css))"`)
	var matches [][]string
	for _, name := range sources {
		data, err := FS.ReadFile(name)
		if err != nil {
			t.Fatalf("read embedded %s: %v", name, err)
		}
		matches = append(matches, re.FindAllStringSubmatch(string(data), -1)...)
	}
	if len(matches) < 7 {
		t.Fatalf("expected at least 7 embedded asset references, found %d", len(matches))
	}
	for _, x := range matches {
		if _, err := FS.ReadFile(x[1]); err != nil {
			t.Errorf("referenced asset %s is not embedded: %v", x[1], err)
		}
	}
}
