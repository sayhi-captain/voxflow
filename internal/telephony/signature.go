package telephony

import (
	"crypto/hmac"
	"crypto/sha1"
	"crypto/subtle"
	"encoding/base64"
	"sort"
	"strings"
)

// ValidateTwilioSignature verifies Twilio's X-Twilio-Signature header using
// HMAC-SHA1 over fullURL concatenated with sorted form key/value pairs, using
// constant-time comparison. Pass nil params for GET/WebSocket upgrade requests.
func ValidateTwilioSignature(authToken, fullURL string, params map[string]string, signature string) bool {
	if authToken == "" || fullURL == "" || signature == "" {
		return false
	}
	var b strings.Builder
	b.WriteString(fullURL)
	if len(params) > 0 {
		keys := make([]string, 0, len(params))
		for k := range params {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			b.WriteString(k)
			b.WriteString(params[k])
		}
	}
	mac := hmac.New(sha1.New, []byte(authToken))
	_, _ = mac.Write([]byte(b.String()))
	expected := base64.StdEncoding.EncodeToString(mac.Sum(nil))
	return subtle.ConstantTimeCompare([]byte(expected), []byte(signature)) == 1
}
