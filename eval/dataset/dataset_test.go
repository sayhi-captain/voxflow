package dataset

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func write(t *testing.T, dir, name, body string) {
	t.Helper()
	if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestAnnotationValidation(t *testing.T) {
	bad := &Annotation{Audio: "a.wav", Lang: "en-US", Spans: []Span{
		{Type: "eot", StartMs: 10, EndMs: 20},
		{Type: "pause", StartMs: 50, EndMs: 50},
		{Type: "wat", StartMs: 0, EndMs: 5},
	}}
	err := bad.Validate()
	if err == nil {
		t.Fatal("expected errors")
	}
	for _, want := range []string{"eot must be a point", "end_ms must exceed", "unknown type"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("missing %q in %v", want, err)
		}
	}
	good := &Annotation{Audio: "a.wav", Lang: "en-US", Spans: []Span{
		{Type: "pause", StartMs: 100, EndMs: 900}, {Type: "eot", StartMs: 2000, EndMs: 2000},
	}}
	if err := good.Validate(); err != nil {
		t.Fatal(err)
	}
}

func TestManifestHashChangesWithAudioBytes(t *testing.T) {
	dir := t.TempDir()
	write(t, dir, "a.json", `{"audio":"a.wav","lang":"en-US","spans":[{"type":"eot","start_ms":5,"end_ms":5}]}`)
	write(t, dir, "a.wav", "RIFFxxxx")
	write(t, dir, "manifest.json", `{"name":"t","lang":"en-US","items":[{"id":"a","annotation":"a.json"}]}`)

	m1, err := LoadManifest(filepath.Join(dir, "manifest.json"))
	if err != nil {
		t.Fatal(err)
	}
	write(t, dir, "a.wav", "RIFFyyyy")
	m2, _ := LoadManifest(filepath.Join(dir, "manifest.json"))
	if m1.Hash == "" || m1.Hash == m2.Hash {
		t.Fatal("dataset hash must change when audio bytes change")
	}
}

func TestLoadRejectsUnknownFieldsAndEmptyManifest(t *testing.T) {
	dir := t.TempDir()
	write(t, dir, "x.json", `{"audio":"a.wav","lang":"en","spans":[],"extra":1}`)
	if _, err := LoadAnnotation(filepath.Join(dir, "x.json")); err == nil {
		t.Fatal("unknown annotation field accepted")
	}
	write(t, dir, "m.json", `{"name":"t","items":[]}`)
	if _, err := LoadManifest(filepath.Join(dir, "m.json")); err == nil {
		t.Fatal("empty manifest accepted")
	}
}
