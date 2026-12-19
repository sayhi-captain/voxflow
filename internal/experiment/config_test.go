package experiment

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestDefaultIsValidAndHashStable(t *testing.T) {
	c := Default()
	if err := c.Validate(); err != nil {
		t.Fatal(err)
	}
	if c.Hash() != Default().Hash() {
		t.Fatal("hash not stable")
	}
	c2 := c
	c2.Endpoint.FixedSilenceMs = 700
	if c.Hash() == c2.Hash() {
		t.Fatal("hash ignores config changes")
	}
}

func TestValidateRejects(t *testing.T) {
	c := Default()
	c.Endpoint.FixedSilenceMs = 64 // below t_trigger
	c.VAD.BlockMs = 20
	err := c.Validate()
	if err == nil || !strings.Contains(err.Error(), "fixed_silence_ms") || !strings.Contains(err.Error(), "block_ms") {
		t.Fatalf("err = %v", err)
	}
}

func TestLoadOverridesAndRejectsUnknown(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "c.json")
	if err := os.WriteFile(p, []byte(`{"endpoint":{"arm":"fixed","fixed_silence_ms":700,"t_trigger_ms":128,"w_min_ms":200,"w_max_ms":1500,"p_hi":0.8,"p_lo":0.3,"no_speech_timeout_ms":10000}}`), 0o644); err != nil {
		t.Fatal(err)
	}
	c, err := Load(p)
	if err != nil || c.Endpoint.FixedSilenceMs != 700 || c.VAD.BlockMs != 32 {
		t.Fatalf("c=%+v err=%v", c.Endpoint, err)
	}
	bad := filepath.Join(dir, "bad.json")
	_ = os.WriteFile(bad, []byte(`{"nope":1}`), 0o644)
	if _, err := Load(bad); err == nil {
		t.Fatal("unknown field accepted")
	}
}

func TestG1BaselineLockedToFixed500(t *testing.T) {
	c := Default()
	if c.Endpoint.Arm != G1BaselineArm || c.Endpoint.FixedSilenceMs != G1BaselineFixedSilenceMs {
		t.Fatalf("G1 baseline drifted: arm=%q fixed_silence_ms=%d, want %q %d",
			c.Endpoint.Arm, c.Endpoint.FixedSilenceMs, G1BaselineArm, G1BaselineFixedSilenceMs)
	}
	c.Endpoint.Arm = ArmDynamicProb
	if err := c.Validate(); err != nil {
		t.Fatalf("dynamic_prob arm failed validation: %v", err)
	}
}
