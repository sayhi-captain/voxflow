package gladia

import "testing"

func TestResolveModelLanguageRouting(t *testing.T) {
	cases := []struct {
		lang      string
		preferred string
		want      string
	}{
		{"en", "", "solaria-3"},
		{"en-US", "", "solaria-3"},
		{"zh", "", "solaria-3"},
		{"zh-CN", "", "solaria-3"},
		{"zh,en", "", "solaria-3"},
		{"multi", "", "solaria-3"},
		// Languages outside solaria-3's 42-language set automatically fall back to solaria-1.
		{"uk", "", "solaria-1"},
		{"af", "solaria-3", "solaria-1"},
		{"en,uk", "", "solaria-1"},
	}
	for _, tc := range cases {
		if got := ResolveModel(tc.lang, tc.preferred); got != tc.want {
			t.Errorf("ResolveModel(%q, %q) = %q, want %q", tc.lang, tc.preferred, got, tc.want)
		}
	}
}
