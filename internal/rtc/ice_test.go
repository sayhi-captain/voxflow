package rtc

import (
	"crypto/hmac"
	"crypto/sha1"
	"encoding/base64"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/sayhi-captain/voxflow/internal/experiment"
	"github.com/sayhi-captain/voxflow/internal/live"
)

func TestBuildClientICEServersWithCoturnSharedSecret(t *testing.T) {
	now := time.Unix(1700000000, 0)
	cfg := Config{
		ICEServers:        []string{"stun:stun.l.google.com:19302", "turn:turn.example.com:3478?transport=udp"},
		TURNSharedSecret:  "my-coturn-secret",
		TURNCredentialTTL: 1800 * time.Second,
	}

	resp := buildClientICEServers(cfg, now)
	if resp.TTL != 1800 {
		t.Fatalf("TTL = %d, want 1800", resp.TTL)
	}
	if len(resp.ICEServers) != 2 {
		t.Fatalf("len(ICEServers) = %d, want 2 (stun + turn)", len(resp.ICEServers))
	}
	stun := resp.ICEServers[0]
	if stun.Username != "" || stun.Credential != "" {
		t.Fatalf("STUN entry should not include credentials: %+v", stun)
	}
	turn := resp.ICEServers[1]
	wantUser := "1700001800:voxflow"
	if turn.Username != wantUser {
		t.Fatalf("TURN username = %q, want %q", turn.Username, wantUser)
	}
	mac := hmac.New(sha1.New, []byte("my-coturn-secret"))
	mac.Write([]byte(wantUser))
	wantCred := base64.StdEncoding.EncodeToString(mac.Sum(nil))
	if turn.Credential != wantCred {
		t.Fatalf("TURN credential = %q, want %q", turn.Credential, wantCred)
	}
}

func TestServeICEAuthAndResponse(t *testing.T) {
	liveSrv, err := live.New(live.Config{
		Experiment: experiment.Default(),
		Token:      "secret-tok",
	})
	if err != nil {
		t.Fatalf("live.New: %v", err)
	}
	s := &Server{
		liveSrv: liveSrv,
		cfg: Config{
			ICEServers:       []string{"stun:stun.example.com:3478", "turns:turn.example.com:5349"},
			TURNSharedSecret: "coturn-key",
		},
	}

	// Missing token -> 401
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodGet, "/rtc/ice", nil)
	s.ServeICE(rec, req)
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("unauthenticated status = %d, want 401", rec.Code)
	}

	// Valid token -> 200 with Cache-Control: no-store and iceServers JSON
	rec = httptest.NewRecorder()
	req = httptest.NewRequest(http.MethodGet, "/rtc/ice?token=secret-tok", nil)
	s.ServeICE(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200", rec.Code)
	}
	if cc := rec.Header().Get("Cache-Control"); !strings.Contains(cc, "no-store") {
		t.Fatalf("Cache-Control = %q, want no-store", cc)
	}
	var body iceConfigResponse
	if err := json.NewDecoder(rec.Body).Decode(&body); err != nil {
		t.Fatalf("decode response: %v", err)
	}
	if len(body.ICEServers) != 2 || body.TTL != 3600 {
		t.Fatalf("unexpected ICE response: %+v", body)
	}
}
