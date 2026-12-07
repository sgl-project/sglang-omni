package settings

import (
	"strings"
	"unicode/utf8"
)

// Reading font presets stored in Appearance.Font. Any other non-empty
// value is preserved as a custom comma-separated font family stack.
const (
	FontDefault = ""
	FontSerif   = "serif"
	FontMono    = "mono"

	// MaxFontLength caps custom font stacks in Appearance.Font.
	MaxFontLength = 256
)

// FontPresets are the preset values offered in Settings → Appearance.
var FontPresets = []string{FontDefault, FontSerif, FontMono}

// Font stacks for the built-in presets, tuned for mixed Latin + CJK text on
// macOS Core Text (and falling back cleanly on Linux/Pango).
const (
	fontStackSerif = "Charter, Songti SC"
	fontStackMono  = "monospace"
)

// NormalizeFont cleans Appearance.Font: known preset aliases normalize to
// their canonical value; any other non-empty value is trimmed, stripped of
// ASCII control characters, and capped at MaxFontLength bytes.
func NormalizeFont(value string) string {
	var b strings.Builder
	b.Grow(min(len(value), MaxFontLength))
	for _, r := range strings.TrimSpace(value) {
		if r < 0x20 || r == 0x7f {
			continue
		}
		n := utf8.RuneLen(r)
		if n < 0 || b.Len()+n > MaxFontLength {
			break
		}
		b.WriteRune(r)
	}
	cleaned := strings.TrimSpace(b.String())
	switch strings.ToLower(cleaned) {
	case "", "default", "sans":
		return FontDefault
	case FontSerif:
		return FontSerif
	case FontMono:
		return FontMono
	default:
		return cleaned
	}
}

// ResolveFont maps Appearance.Font to the font family string passed to the
// UI text engine ("" uses the system font).
func ResolveFont(value string) string {
	normalized := NormalizeFont(value)
	switch normalized {
	case FontDefault:
		return ""
	case FontSerif:
		return fontStackSerif
	case FontMono:
		return fontStackMono
	default:
		return normalized
	}
}

// IsCustomFont reports whether value is a non-empty custom font stack
// outside FontPresets.
func IsCustomFont(value string) bool {
	normalized := NormalizeFont(value)
	return normalized != FontDefault && normalized != FontSerif && normalized != FontMono
}
