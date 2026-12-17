package web

import (
	"regexp"
	"testing"
)

// Every script the page loads must be embedded, or the browser client breaks
// silently (404 on an AudioWorklet module only shows up in the console).
func TestReferencedAssetsAreEmbedded(t *testing.T) {
	html, err := FS.ReadFile("index.html")
	if err != nil {
		t.Fatal(err)
	}
	re := regexp.MustCompile(`(?:src="|addModule\(")([\w.-]+\.js)"`)
	m := re.FindAllStringSubmatch(string(html), -1)
	if len(m) < 3 {
		t.Fatalf("expected at least 3 script references, found %d", len(m))
	}
	for _, x := range m {
		if _, err := FS.ReadFile(x[1]); err != nil {
			t.Errorf("index.html references %s which is not embedded: %v", x[1], err)
		}
	}
}
