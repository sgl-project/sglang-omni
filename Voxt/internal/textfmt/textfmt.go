// Package textfmt applies deterministic post-processing formatting rules
// (punctuation display and CJK/Latin/digit spacing) to transcribed text
// without relying on an LLM.
package textfmt

import (
	"strings"
	"unicode"
	"unicode/utf8"
)

// PunctuationMode controls how trailing punctuation is handled.
type PunctuationMode string

const (
	// PunctuationKeep leaves all punctuation unchanged.
	PunctuationKeep PunctuationMode = "keep"
	// PunctuationNoEnd removes trailing punctuation on each line (keeping
	// book title marks, colons, and % / ℃ immediately after a digit).
	PunctuationNoEnd PunctuationMode = "noEnd"
)

// SpacingMode controls spacing between CJK ideographs and ASCII letters or digits.
type SpacingMode string

const (
	// SpacingOff leaves all existing spaces unchanged.
	SpacingOff SpacingMode = "off"
	// SpacingRemove removes horizontal spaces between CJK characters and
	// ASCII letters, digits, or attached prefix/suffix symbols, while leaving
	// spaces between English words untouched.
	SpacingRemove SpacingMode = "remove"
	// SpacingAdd inserts a single ASCII space between CJK characters and
	// ASCII letters, digits, or attached prefix/suffix symbols (e.g. %, $, C++).
	SpacingAdd SpacingMode = "add"
)

// Options controls which deterministic formatting rules run.
type Options struct {
	Punctuation PunctuationMode
	Spacing     SpacingMode
}

// Enabled reports whether any formatting rule is active.
func (o Options) Enabled() bool {
	return o.Punctuation == PunctuationNoEnd || o.Spacing == SpacingAdd || o.Spacing == SpacingRemove
}

// Format applies the configured deterministic formatting rules to text.
func Format(text string, opt Options) string {
	if text == "" || !opt.Enabled() {
		return text
	}
	out := text
	switch opt.Spacing {
	case SpacingAdd:
		out = insertAutoSpace(out)
	case SpacingRemove:
		out = removeBoundarySpace(out)
	}
	if opt.Punctuation == PunctuationNoEnd {
		out = stripTrailingPunctuationLines(out)
	}
	return out
}

// stripTrailingPunctuationLines strips trailing punctuation on each line
// while preserving every original line break sequence verbatim.
func stripTrailingPunctuationLines(s string) string {
	var b strings.Builder
	b.Grow(len(s))
	start := 0
	for i := 0; i < len(s); {
		r, size := utf8.DecodeRuneInString(s[i:])
		if r == '\r' && i+1 < len(s) && s[i+1] == '\n' {
			b.WriteString(stripLineEndPunctuation(s[start:i]))
			b.WriteString("\r\n")
			i += 2
			start = i
			continue
		}
		if isLineBreak(r) {
			b.WriteString(stripLineEndPunctuation(s[start:i]))
			b.WriteString(s[i : i+size])
			i += size
			start = i
			continue
		}
		i += size
	}
	b.WriteString(stripLineEndPunctuation(s[start:]))
	return b.String()
}

func isLineBreak(r rune) bool {
	return (r >= '\n' && r <= '\r') || r == 0x0085 || r == 0x2028 || r == 0x2029
}

// stripLineEndPunctuation removes trailing punctuation from a single line
// while keeping trailing whitespace intact. It follows common CJK IME
// remove-end-of-sentence exceptions (preserving 《, 》, ：, :, and % / ℃ after a
// digit), avoids breaking paired quotes/brackets at line end, and removes
// consecutive sentence-end punctuation (e.g. "……", "...", "？！", "！！") so
// the operation is clean and idempotent.
func stripLineEndPunctuation(line string) string {
	trimmed := strings.TrimRightFunc(line, unicode.IsSpace)
	if trimmed == "" {
		return line
	}
	suffix := line[len(trimmed):]
	runes := []rune(trimmed)
	cut := len(runes)
	for cut > 0 && isStrippableEndPunct(runes, cut-1) {
		cut--
	}
	if cut == len(runes) {
		return line
	}
	return string(runes[:cut]) + suffix
}

func isStrippableEndPunct(runes []rune, idx int) bool {
	r := runes[idx]
	if !unicode.IsPunct(r) {
		return false
	}
	// Preserve colons and paired opening/closing quotes & brackets (incl. 《 》).
	if r == '：' || r == ':' || r == '"' || r == '\'' ||
		unicode.In(r, unicode.Ps, unicode.Pe, unicode.Pi, unicode.Pf) {
		return false
	}
	// Preserve % and ℃ immediately following a digit (e.g. "50%", "20℃").
	if (r == '%' || r == '℃') && idx > 0 && unicode.IsDigit(runes[idx-1]) {
		return false
	}
	return true
}

// insertAutoSpace inserts a single ASCII space between CJK ideographs and
// ASCII alphanumeric tokens (plus closely attached symbols such as %, $, ¥, `).
func insertAutoSpace(s string) string {
	runes := []rune(s)
	if len(runes) < 2 {
		return s
	}
	var b strings.Builder
	b.Grow(len(s) + len(runes)/8)
	for i, r := range runes {
		if i > 0 && needsSpaceBetween(runes, i-1, i) {
			b.WriteByte(' ')
		}
		b.WriteRune(r)
	}
	return b.String()
}

// removeBoundarySpace deletes horizontal space runs that sit directly between
// a CJK ideograph and an ASCII alphanumeric token (or closely attached
// prefix/suffix symbol), leaving spaces between Latin words untouched.
func removeBoundarySpace(s string) string {
	runes := []rune(s)
	if len(runes) < 3 {
		return s
	}
	var b strings.Builder
	b.Grow(len(s))
	for i := 0; i < len(runes); {
		if isHorizontalSpace(runes[i]) {
			j := i
			for j < len(runes) && isHorizontalSpace(runes[j]) {
				j++
			}
			if i > 0 && j < len(runes) && isBoundaryPair(runes, i-1, j) {
				i = j
				continue
			}
			for k := i; k < j; k++ {
				b.WriteRune(runes[k])
			}
			i = j
			continue
		}
		b.WriteRune(runes[i])
		i++
	}
	return b.String()
}

func isBoundaryPair(runes []rune, leftIdx, rightIdx int) bool {
	left, right := runes[leftIdx], runes[rightIdx]
	if isCJK(left) {
		return isASCIIAlnum(right) || isPrefixBeforeAlnum(runes, rightIdx)
	}
	if isCJK(right) {
		return isASCIIAlnum(left) || isSuffixAfterAlnum(runes, leftIdx)
	}
	return false
}

func needsSpaceBetween(runes []rune, prevIdx, curIdx int) bool {
	return isBoundaryPair(runes, prevIdx, curIdx)
}

func isPrefixBeforeAlnum(runes []rune, idx int) bool {
	return isAttachedPrefix(runes[idx]) && idx+1 < len(runes) && isASCIIAlnum(runes[idx+1])
}

func isSuffixAfterAlnum(runes []rune, idx int) bool {
	r := runes[idx]
	if isAttachedSuffix(r) && idx > 0 && isASCIIAlnum(runes[idx-1]) {
		return true
	}
	// Handle double-char suffixes like "C++语言"
	return r == '+' && idx >= 2 && runes[idx-1] == '+' && isASCIIAlnum(runes[idx-2])
}

func isHorizontalSpace(r rune) bool {
	return r == ' ' || r == '\u00A0' || r == '\u2002' || r == '\u2003' ||
		r == '\u2009' || r == '\u200A' || r == '\u202F' || r == '\u3000'
}

func isAttachedPrefix(r rune) bool {
	switch r {
	case '$', '¥', '€', '£', '#', '@', '`', '(', '[':
		return true
	}
	return false
}

func isAttachedSuffix(r rune) bool {
	switch r {
	case '%', '‰', '℃', '`', ')', ']', '#', '+':
		return true
	}
	return false
}

func isASCIILetter(r rune) bool {
	return (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z')
}

func isASCIIDigit(r rune) bool {
	return r >= '0' && r <= '9'
}

func isASCIIAlnum(r rune) bool {
	return isASCIILetter(r) || isASCIIDigit(r)
}

func isCJK(r rune) bool {
	return (r >= 0x4E00 && r <= 0x9FFF) || // CJK Unified Ideographs
		(r >= 0x3400 && r <= 0x4DBF) || // CJK Extension A
		(r >= 0xF900 && r <= 0xFAFF) || // CJK Compatibility Ideographs
		(r >= 0x20000 && r <= 0x2A6DF) || // CJK Extension B
		(r >= 0x2A700 && r <= 0x2B73F) || // CJK Extension C
		(r >= 0x2B740 && r <= 0x2B81F) || // CJK Extension D
		(r >= 0x2B820 && r <= 0x2CEAF) || // CJK Extension E
		(r >= 0x2CEB0 && r <= 0x2EBEF) || // CJK Extension F
		(r >= 0x30000 && r <= 0x323AF) // CJK Extension G & H
}
