package asr

import (
	"strings"
	"unicode"
	"unicode/utf8"
)

// FitHints cleans the hints (one line each, trimmed, no duplicates by case)
// and keeps the first ones up to maxTerms and about maxTokens, 0 being no
// limit. The hints come most recently changed first, so the oldest go.
func FitHints(hints []string, maxTerms, maxTokens int) []string {
	var out []string
	seen := map[string]bool{}
	tokens := 0
	for _, h := range hints {
		w := strings.Join(strings.Fields(h), " ")
		k := strings.ToLower(w)
		if w == "" || seen[k] {
			continue
		}
		tokens += estimateTokens(w)
		if maxTerms > 0 && len(out) == maxTerms || maxTokens > 0 && tokens > maxTokens {
			break
		}
		seen[k] = true
		out = append(out, w)
	}
	return out
}

// estimateTokens guesses a word's token count: one per CJK (or other
// non-Latin letter) rune, one per run of Latin letters or digits. It is
// rough, but errs on the side of sending fewer words.
func estimateTokens(s string) int {
	n := 0
	inWord := false
	for _, r := range s {
		switch {
		case r < utf8.RuneSelf && (unicode.IsLetter(r) || unicode.IsDigit(r)):
			if !inWord {
				n++
			}
			inWord = true
		case unicode.IsSpace(r) || unicode.IsPunct(r):
			inWord = false
		default:
			n++
			inWord = false
		}
	}
	return max(n, 1)
}
