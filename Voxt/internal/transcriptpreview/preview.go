// Package transcriptpreview builds offline documents for formatted results.
package transcriptpreview

import (
	_ "embed"
	"encoding/json"
	"fmt"
	"strings"
)

//go:embed katex.min.js
var katex string

//go:embed preview.js
var script string

//go:embed preview.css
var css string

// Update is sent to an existing page as the model writes its answer.
type Update struct {
	HTML      string `json:"html"`
	Version   uint64 `json:"version"`
	Streaming bool   `json:"streaming"`
}

const defaultCSSFont = "-apple-system, BlinkMacSystemFont, sans-serif"

// cssFontFamily turns a comma-separated font stack into a safe CSS
// font-family value, keeping system-ui fallbacks at the end.
func cssFontFamily(stack string) string {
	var parts []string
	for _, raw := range strings.Split(stack, ",") {
		name := strings.Map(func(r rune) rune {
			switch {
			case r < 0x20 || r == 0x7f:
				return -1
			case r == ';' || r == '{' || r == '}' || r == '<' || r == '>' || r == '\\' || r == '"' || r == '\'':
				return -1
			}
			return r
		}, strings.TrimSpace(raw))
		name = strings.TrimSpace(name)
		if name == "" {
			continue
		}
		switch strings.ToLower(name) {
		case "monospace", "ui-monospace":
			parts = append(parts, "ui-monospace", "SFMono-Regular", "Menlo", "monospace")
		case "serif", "ui-serif", "sans-serif", "system-ui", "-apple-system", "blinkmacsystemfont":
			parts = append(parts, name)
		default:
			parts = append(parts, `"`+name+`"`)
		}
	}
	if len(parts) == 0 {
		return defaultCSSFont
	}
	return strings.Join(parts, ", ") + ", " + defaultCSSFont
}

// Page embeds the renderer and the JSON-escaped markup in a self-contained page.
func Page(update Update, size, rightPadding float32, textColor, linkColor, backgroundColor, fontFamily string, dark bool) string {
	data, _ := json.Marshal(update)
	scheme := "light"
	if dark {
		scheme = "dark"
	}
	return fmt.Sprintf(`<!doctype html>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'nonce-preview'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<style>:root{color-scheme:%s;color:%s;--link:%s;--background:%s;--font:%s;font-size:%gpx;--padding-right:%gpx}%s</style>
<main id="transcript"></main>
<script type="application/json" id="transcript-data">%s</script>
<script nonce="preview">%s</script><script nonce="preview">%s</script>`, scheme, textColor, linkColor, backgroundColor, cssFontFamily(fontFamily), size, rightPadding, css, data, katex, script)
}
