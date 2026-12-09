package compose

import (
	"regexp"
	"strings"
	"unicode"
	"unicode/utf8"
)

// verbatim are the stretches SpaceCJK leaves as written, their edges too:
// code, LaTeX, URLs, e-mail addresses, @mentions and relative paths.
var verbatim = regexp.MustCompile("(?s)```.*?```|`[^`\n]*`|\\\\\\(.*?\\\\\\)|\\\\\\[.*?\\\\\\]" +
	`|[A-Za-z][A-Za-z0-9+.-]*://[!-~]+|www\.[!-~]+` +
	`|[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+|@[A-Za-z0-9_.-]+` +
	`|[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+){2,}|[A-Za-z0-9_-]+(?:/[A-Za-z0-9_.-]+)+\.[A-Za-z][A-Za-z0-9]*` +
	`|[A-Za-z]:\\[!-~]+`)

// absolutePath is a path from the home or the current folder, or of two
// folders or more from the root (its group 1), not after a letter or
// digit: "A/B" and "两者/GPU" are no paths.
var absolutePath = regexp.MustCompile(`(?:^|[^A-Za-z0-9_.])((?:~|\.{1,2})/[A-Za-z0-9_.@%+-]+(?:/[A-Za-z0-9_.@%+-]*)*|/[A-Za-z0-9_.@%+-]+(?:/[A-Za-z0-9_.@%+-]*)+)`)

// ChineseSpacing says whether text is written with Chinese characters
// spaced from Latin letters and digits: it has Chinese characters and no
// Japanese kana or Korean hangul, which are not spaced so (the katakana
// middle dot and long vowel mark of Chinese transliterations aside).
func ChineseSpacing(text string) bool {
	han := false
	for _, r := range text {
		switch {
		case r == '・' || r == 'ー':
		case unicode.In(r, unicode.Hiragana, unicode.Katakana, unicode.Hangul):
			return false
		case unicode.Is(unicode.Han, r):
			han = true
		}
	}
	return han
}

// SpaceBetween says whether Chinese spacing puts a space between
// neighbours a and b: a Chinese character and a Latin letter or digit, or a
// Latin letter, digit or % and a Chinese character.
func SpaceBetween(a, b rune) bool {
	latin := func(r rune) bool { return r < utf8.RuneSelf && (unicode.IsLetter(r) || unicode.IsDigit(r)) }
	han := func(r rune) bool { return unicode.Is(unicode.Han, r) }
	return han(a) && latin(b) || (latin(a) || a == '%') && han(b)
}

// SpaceCJK puts a space where text, written with Chinese spacing
// (ChineseSpacing), has a Chinese character touch a Latin letter or digit
// (SpaceBetween): "跟进一下prompt" is "跟进一下 prompt", "usage的" "usage 的",
// "2万行" "2 万行". A language model drops such a space now and then, and a
// word put into a cleaned-up text can come without one, so this rule does
// not depend on either. Nothing else changes: no space goes, none goes next
// to punctuation, and the verbatim stretches (code, URLs, e-mail addresses,
// paths, @mentions) and the keep texts (the user's snippets) stay as
// written, their edges too.
func SpaceCJK(text string, keep ...string) string {
	if !ChineseSpacing(text) {
		return text
	}
	fixed := make([]bool, len(text)+1)
	hold := func(start, end int) {
		for i := start; i < end; i++ {
			fixed[i] = true
		}
	}
	for _, m := range verbatim.FindAllStringIndex(text, -1) {
		hold(m[0], m[1])
	}
	for _, m := range absolutePath.FindAllStringSubmatchIndex(text, -1) {
		hold(m[2], m[3])
	}
	for _, k := range keep {
		if k = strings.TrimSpace(k); k == "" {
			continue
		}
		for at := 0; ; {
			i := strings.Index(text[at:], k)
			if i < 0 {
				break
			}
			hold(at+i, at+i+len(k))
			at += i + len(k)
		}
	}
	var b strings.Builder
	prev, prevAt := rune(-1), 0
	for i, r := range text {
		if prev >= 0 && !fixed[prevAt] && !fixed[i] && SpaceBetween(prev, r) {
			b.WriteByte(' ')
		}
		b.WriteRune(r)
		prev, prevAt = r, i
	}
	return b.String()
}
