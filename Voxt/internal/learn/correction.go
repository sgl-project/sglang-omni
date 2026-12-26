package learn

import (
	"regexp"
	"slices"
	"strings"
	"unicode"

	"github.com/sgl-project/sglang-omni/Voxt/internal/lang"
)

// A correction of a name may join several spoken pieces into one identifier.
// Project its boundaries back onto the original text so "S G Life" stays intact.
func identifierWindow(base, final []rune, start, suffix int) (window, bool) {
	end := len(final) - suffix
	for _, r := range final[start:end] {
		if !isASCIIWord(r) && r != '.' {
			return window{}, false
		}
	}
	left, right := start, end
	for left > 0 && isASCIIWord(final[left-1]) {
		left--
	}
	for right < len(final) && isASCIIWord(final[right]) {
		right++
	}
	if left == right || !strings.ContainsFunc(string(final[left:right]), unicode.IsLetter) {
		return window{}, false
	}
	// Let the normal word expansion handle dotted names and contractions.
	if left > 0 && strings.ContainsRune(".'+", final[left-1]) || right < len(final) && strings.ContainsRune(".'+", final[right]) {
		return window{}, false
	}
	oldEnd := len(base) - (len(final) - right)
	return window{baseStart: left, baseEnd: oldEnd, before: strings.TrimSpace(string(base[left:oldEnd])), after: string(final[left:right])}, true
}

func allHan(s string) bool {
	for _, r := range s {
		if !isIdeograph(r) {
			return false
		}
	}
	return s != ""
}

// A tokenizer may split a compound such as 企业微信 into 企业 and 微信.
// Require a phrase boundary on both sides before suggesting either part.
var (
	hanLeft  = regexp.MustCompile(`(的|了|把|将|给|用|从|到|在|是|有|打开|查看|检查|更新|一下)$`)
	hanRight = regexp.MustCompile(`^(的|了|吧|呢|吗|里|上|下|给|和|是|在|就|也|看看)`)
)

// Localize a homophone edit to the word containing it, keeping both
// spellings aligned. A rewrite across words is not one dictionary entry.
func hanCorrection(before, after string) (term, heard string) {
	a, b := []rune(before), []rune(after)
	if len(a) != len(b) || len(b) > maxExactLength {
		return "", ""
	}
	lo, hi := 0, len(b)
	for lo < hi && a[lo] == b[lo] {
		lo++
	}
	for hi > lo && a[hi-1] == b[hi-1] {
		hi--
	}
	if lo == hi || hi-lo > maxChineseRunes {
		return "", ""
	}
	sound := lang.MandarinPinyin(string(b[lo:hi]))
	if sound == "" {
		// Without a tokenizer, only a short, already isolated spelling is usable.
		if len(b) == 2 {
			return after, before
		}
		return "", ""
	}
	if sound != lang.MandarinPinyin(string(a[lo:hi])) {
		return "", ""
	}
	if len(b) == 2 {
		return after, before
	}
	l, r, ok := lang.ChineseWord(after, lo, hi)
	if term, heard := boundedTerm(a, b, after, l, r, ok); term != "" {
		return term, heard
	}
	return nounCorrection(a, b, lo, hi, l, r, ok)
}

func boundedTerm(a, b []rune, after string, l, r int, ok bool) (string, string) {
	if !ok {
		return "", ""
	}
	// Permit one more token for a compound between explicit phrase boundaries.
	leftBound := l == 0 || hanLeft.MatchString(string(b[:l]))
	rightBound := r == len(b) || hanRight.MatchString(string(b[r:]))
	switch {
	case !leftBound && !rightBound:
		return "", ""
	case !leftBound:
		prev, _, found := lang.ChineseWord(after, l-1, l)
		if !found || prev == 0 || !hanLeft.MatchString(string(b[:prev])) {
			return "", ""
		}
		l = prev
	case !rightBound:
		_, next, found := lang.ChineseWord(after, r, r+1)
		if !found || l == 0 || next == len(b) || !strings.ContainsRune("的了吧呢吗就也", b[next]) {
			return "", ""
		}
		r = next
	}
	if r-l < 2 || r-l > maxChineseRunes {
		return "", ""
	}
	return string(b[l:r]), string(a[l:r])
}

// Compare compact spellings so spacing and punctuation in a name do not count
// against it. Distinct words between two changes indicate a rewrite.
func relatedSpelling(heard, term string) bool {
	if strings.ContainsFunc(term, isIdeograph) {
		return !strings.ContainsFunc(term, isASCIIWord)
	}
	if !strings.ContainsFunc(term, isASCIIWord) {
		return true
	}
	transliteration := strings.ContainsFunc(heard, isIdeograph)
	if transliteration {
		if strings.ContainsAny(term, " \t") || len([]rune(heard)) > maxChineseRunes {
			return false
		}
		pinyin := lang.MandarinPinyin(heard)
		if pinyin == "" {
			return true
		}
		heard = pinyin
	} else if strings.ContainsFunc(heard+term, func(r rune) bool { return r > unicode.MaxASCII && unicode.IsLetter(r) }) {
		return true
	}
	compact := func(s string) string {
		return strings.Map(func(r rune) rune {
			if unicode.IsLetter(r) || unicode.IsDigit(r) {
				return unicode.ToLower(r)
			}
			return -1
		}, s)
	}
	a, b := compact(heard), compact(term)
	if a == b {
		return true
	}
	if a == "" || b == "" || b == a+"s" || a == b+"s" || strings.HasSuffix(a, b) || strings.HasSuffix(b, a) {
		return false
	}
	old, next := strings.Fields(fold(heard)), strings.Fields(fold(term))
	if len(old) > 2 && len(next) > 2 {
		for _, w := range next[1 : len(next)-1] {
			if slices.Contains(old[1:len(old)-1], w) {
				return false
			}
		}
	}
	distance := levenshtein([]rune(a), []rune(b))
	length := max(len(a), len(b))
	p, q := consonants(a), consonants(b)
	if transliteration {
		return 2*distance <= length || len(p) > 0 && len(q) > 0 && 2*levenshtein([]rune(p), []rune(q)) <= max(len(p), len(q))
	}
	if p == q && 2*distance <= length {
		return true
	}
	if unicode.IsUpper(rune(heard[0])) && unicode.IsUpper(rune(term[0])) && !strings.Contains(heard, " ") && length >= 6 {
		return 10*distance <= 3*length
	}
	if 5*distance <= 2*length {
		return true
	}
	return a[0] == b[0] && 5*distance <= 3*length && min(len(p), len(q)) >= 3 && levenshtein([]rune(p), []rune(q)) <= 1
}

func consonants(s string) string {
	return strings.Map(func(r rune) rune {
		switch r {
		case 'a', 'e', 'i', 'o', 'u', 'y', 'h':
			return -1
		case 'b', 'p':
			return 'b'
		case 't', 'd':
			return 't'
		case 'c', 's', 'z', 'k', 'g':
			return 'k'
		case 'v', 'f', 'w':
			return 'f'
		}
		return r
	}, s)
}
