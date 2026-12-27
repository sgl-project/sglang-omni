// Package textfmt implements deterministic, Unicode-driven formatting rules
// applied after speech transcription (and optional LLM cleanup / user rules).
// Zero external dependencies; mirrored 1:1 in Swift for the zero-Go iOS
// keyboard extension (TranscribeTextFormatter.swift).
package textfmt

import (
	"regexp"
	"strings"
	"unicode"
	"unicode/utf8"
)

// ChineseSpacingMode controls automatic half-width spaces between Han
// characters and adjacent ASCII letters/digits.
type ChineseSpacingMode string

const (
	ChineseSpacingOff            ChineseSpacingMode = "off"
	ChineseSpacingLatin          ChineseSpacingMode = "latin"
	ChineseSpacingLatinAndDigits ChineseSpacingMode = "latin_and_digits"
)

// Options configures deterministic formatting. The zero value is a strict no-op.
type Options struct {
	OmitTrailingPeriod bool
	ChineseSpacing     ChineseSpacingMode
}

// ParseChineseSpacing normalizes raw string values from JSON/settings.
// Empty or unrecognized values map to ChineseSpacingOff so zero-value configs
// remain safe no-ops.
func ParseChineseSpacing(raw string) ChineseSpacingMode {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case string(ChineseSpacingOff):
		return ChineseSpacingOff
	case string(ChineseSpacingLatin):
		return ChineseSpacingLatin
	case string(ChineseSpacingLatinAndDigits):
		return ChineseSpacingLatinAndDigits
	default:
		return ChineseSpacingOff
	}
}

// Protected inline spans that deterministic spacing and trailing-period
// stripping must never mutate internally.
var protectedSpanRE = regexp.MustCompile(
	"(?:" +
		"```[\\s\\S]*?```" + // fenced code
		"|`[^`\\n]+`" + // inline code
		"|!?\\[[^\\]]*\\]\\([^)\\s]+\\)" + // markdown image / link
		"|https?://[^\\s\\p{Han}，。！？；：（）【】「」《》]+" + // URLs
		"|[A-Za-z0-9._%+\\-]+@[A-Za-z0-9.\\-]+\\.[A-Za-z]{2,}" + // emails
		"|(?:[A-Za-z0-9_.\\-]+/)+[A-Za-z0-9_.\\-]+" + // file paths
		"|\\\\\\([^\\n]+?\\\\\\)" + // inline LaTeX \(...\)
		"|\\\\\\[[^\\n]+?\\\\\\]" + // display LaTeX \[...\]
		")",
)

// Format applies configured spacing and trailing-period rules deterministically.
func Format(text string, opts Options) string {
	if text == "" {
		return text
	}
	out := applyChineseSpacing(text, opts.ChineseSpacing)
	out = applyOmitTrailingPeriod(out, opts.OmitTrailingPeriod)
	return out
}

func isHan(r rune) bool {
	return unicode.Is(unicode.Han, r)
}

func hasKana(s string) bool {
	for _, r := range s {
		if unicode.In(r, unicode.Hiragana, unicode.Katakana) {
			return true
		}
	}
	return false
}

func isASCIILetter(r rune) bool {
	return (r >= 'A' && r <= 'Z') || (r >= 'a' && r <= 'z')
}

func isASCIIDigit(r rune) bool {
	return r >= '0' && r <= '9'
}

func isCurrency(r rune) bool {
	return r == '$' || r == '¥' || r == '€' || r == '£'
}

func isNonPeriodSentenceEnd(r rune) bool {
	switch r {
	case '?', '？', '؟', '!', '！', '‽', '⁉', '⁈', '¿', '¡':
		return true
	default:
		return false
	}
}

func shouldSpaceBeforeSpan(span string) bool {
	first, _ := utf8.DecodeRuneInString(span)
	return first != '`' && first != '\\' && first != '[' && first != '!'
}

func shouldSpaceAfterSpan(span string) bool {
	last, _ := utf8.DecodeLastRuneInString(span)
	return last != '`' && last != '\\' && last != ')'
}

func applyChineseSpacingPlain(s string, includeDigits bool) string {
	runes := []rune(s)
	if len(runes) < 2 {
		return s
	}
	var b strings.Builder
	b.Grow(len(s) + 16)
	for i := 0; i < len(runes); i++ {
		r := runes[i]
		b.WriteRune(r)
		if i+1 >= len(runes) {
			continue
		}
		next := runes[i+1]

		if isHan(r) {
			if isASCIILetter(next) {
				b.WriteByte(' ')
			} else if includeDigits && isASCIIDigit(next) {
				b.WriteByte(' ')
			} else if includeDigits && isCurrency(next) && i+2 < len(runes) && isASCIIDigit(runes[i+2]) {
				b.WriteByte(' ')
			}
			continue
		}

		if isHan(next) {
			if isASCIILetter(r) {
				b.WriteByte(' ')
			} else if includeDigits && isASCIIDigit(r) {
				b.WriteByte(' ')
			} else if includeDigits && r == '%' && i > 0 && isASCIIDigit(runes[i-1]) {
				b.WriteByte(' ')
			}
		}
	}
	return b.String()
}

func applyChineseSpacing(s string, mode ChineseSpacingMode) string {
	if (mode != ChineseSpacingLatin && mode != ChineseSpacingLatinAndDigits) || s == "" {
		return s
	}
	// Skip Japanese text (Kanji mixed with Hiragana/Katakana).
	if hasKana(s) {
		return s
	}
	includeDigits := mode == ChineseSpacingLatinAndDigits
	locs := protectedSpanRE.FindAllStringIndex(s, -1)
	if len(locs) == 0 {
		return applyChineseSpacingPlain(s, includeDigits)
	}
	var b strings.Builder
	b.Grow(len(s) + 16)
	cursor := 0
	for _, loc := range locs {
		prefix := s[cursor:loc[0]]
		span := s[loc[0]:loc[1]]
		if prefix != "" {
			spacedPrefix := applyChineseSpacingPlain(prefix, includeDigits)
			b.WriteString(spacedPrefix)
			lastRune, _ := utf8.DecodeLastRuneInString(spacedPrefix)
			if isHan(lastRune) && shouldSpaceBeforeSpan(span) {
				b.WriteByte(' ')
			}
		}
		b.WriteString(span)
		cursor = loc[1]
		if cursor < len(s) {
			nextRune, _ := utf8.DecodeRuneInString(s[cursor:])
			if isHan(nextRune) && shouldSpaceAfterSpan(span) {
				b.WriteByte(' ')
			}
		}
	}
	if cursor < len(s) {
		b.WriteString(applyChineseSpacingPlain(s[cursor:], includeDigits))
	}
	return b.String()
}

func endsWithProtectedSpan(s string) bool {
	locs := protectedSpanRE.FindAllStringIndex(s, -1)
	return len(locs) > 0 && locs[len(locs)-1][1] == len(s)
}

func applyOmitTrailingPeriod(s string, omit bool) string {
	if !omit {
		return s
	}
	trimmed := strings.TrimRight(s, " \t")
	if trimmed == "" || endsWithProtectedSpan(trimmed) {
		return s
	}
	lastR, sz := utf8.DecodeLastRuneInString(trimmed)
	if !unicode.Is(unicode.STerm, lastR) || isNonPeriodSentenceEnd(lastR) {
		return s
	}
	without := trimmed[:len(trimmed)-sz]
	if without == "" {
		return trimmed
	}
	// Strip a single stray trailing '。' immediately after an ellipsis.
	if lastR == '。' && (strings.HasSuffix(without, "...") || strings.HasSuffix(without, "……")) {
		return without
	}
	prevR, psz := utf8.DecodeLastRuneInString(without)
	// Preserve consecutive sentence-ending periods (e.g. "..", "...", "。。", "।।", "۔۔").
	if prevR == lastR {
		return trimmed
	}
	// Preserve abbreviations ending in ASCII period (e.g. "U.S.", "e.g.", "i.e.", "a.m.").
	if lastR == '.' && isASCIILetter(prevR) {
		beforePrev := without[:len(without)-psz]
		if strings.HasSuffix(beforePrev, ".") {
			return trimmed
		}
	}
	return without
}
