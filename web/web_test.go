package web

import (
	"regexp"
	"testing"
)

// Every asset the page or its scripts load must be embedded, or the browser
// client breaks silently (404 on an AudioWorklet module only shows up in the console).
func TestReferencedAssetsAreEmbedded(t *testing.T) {
	html, err := FS.ReadFile("index.html")
	if err != nil {
		t.Fatal(err)
	}
	appJS, err := FS.ReadFile("app.js")
	if err != nil {
		t.Fatal(err)
	}
	re := regexp.MustCompile(`(?:src="|href="|addModule\(")([\w.-]+\.(?:js|css))"`)
	matches := append(
		re.FindAllStringSubmatch(string(html), -1),
		re.FindAllStringSubmatch(string(appJS), -1)...,
	)
	if len(matches) < 5 {
		t.Fatalf("expected at least 5 embedded asset references, found %d", len(matches))
	}
	for _, x := range matches {
		if _, err := FS.ReadFile(x[1]); err != nil {
			t.Errorf("referenced asset %s is not embedded: %v", x[1], err)
		}
	}
}
