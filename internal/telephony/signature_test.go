package telephony

import (
	"crypto/hmac"
	"crypto/sha1"
	"encoding/base64"
	"testing"
)

func computeTestTwilioSig(token, data string) string {
	mac := hmac.New(sha1.New, []byte(token))
	_, _ = mac.Write([]byte(data))
	return base64.StdEncoding.EncodeToString(mac.Sum(nil))
}

func TestValidateTwilioSignature(t *testing.T) {
	token := "test-auth-token-12345"
	rawURL := "wss://voice.example.test/twilio/stream"

	// GET / WebSocket upgrade (no form params).
	sig := computeTestTwilioSig(token, rawURL)
	if !ValidateTwilioSignature(token, rawURL, nil, sig) {
		t.Fatal("expected valid signature for empty params")
	}
	if ValidateTwilioSignature(token, rawURL, nil, sig+"x") {
		t.Fatal("expected invalid signature to fail")
	}
	if ValidateTwilioSignature("", rawURL, nil, sig) {
		t.Fatal("expected empty token to fail")
	}

	// POST webhook with form params sorted lexicographically by key.
	params := map[string]string{
		"From":    "+15551234567",
		"CallSid": "CA123456",
		"To":      "+15559876543",
	}
	postSig := computeTestTwilioSig(token, rawURL+"CallSidCA123456From+15551234567To+15559876543")
	if !ValidateTwilioSignature(token, rawURL, params, postSig) {
		t.Fatal("expected valid signature for sorted POST params")
	}
	if ValidateTwilioSignature("wrong-token", rawURL, params, postSig) {
		t.Fatal("expected wrong token to fail")
	}
}
