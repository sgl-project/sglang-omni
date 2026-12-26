package asr

import "testing"

func TestEstimateTokens(t *testing.T) {
	for s, want := range map[string]int{"Voxt": 1, "Visual Studio Code": 3, "火山引擎": 4, "GPT-4o": 2, "": 1} {
		if got := estimateTokens(s); got != want {
			t.Errorf("estimateTokens(%q) = %d, want %d", s, got, want)
		}
	}
}
