package settings

import "strings"

// Reading font presets stored in Appearance.Font.
const (
	FontDefault = ""
	FontSerif   = "serif"
	FontMono    = "mono"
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
// their canonical value; any other value falls back to FontDefault.
func NormalizeFont(value string) string {
	switch strings.ToLower(strings.TrimSpace(value)) {
	case FontSerif:
		return FontSerif
	case FontMono:
		return FontMono
	default:
		return FontDefault
	}
}

// ResolveFont maps Appearance.Font to the font family string passed to the
// UI text engine ("" uses the system font).
func ResolveFont(value string) string {
	switch NormalizeFont(value) {
	case FontSerif:
		return fontStackSerif
	case FontMono:
		return fontStackMono
	default:
		return ""
	}
}
