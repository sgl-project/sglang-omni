package main

import (
	"os"
	"regexp"
	"strings"
	"testing"
)

// TestCardsShareTextStyles: the floating cards draw a title, a head, a note,
// a hint, a label or a menu row with card_text.go's styles, so the same kind
// of text looks the same on each card. The meeting-detected card's 12.5 and
// 13 point titles and the Rewrite card's 12 point Send stood apart before.
// A line with its own colour (a warning, a timer, the quoted selection)
// keeps its own style.
func TestCardsShareTextStyles(t *testing.T) {
	sized := regexp.MustCompile(`FontSize\(\d+(\.\d+)?\)`)
	own := regexp.MustCompile(`monospace|tnum|mtWarn|Danger|ovCardText`)
	for _, file := range []string{
		"overlay_card_view.go", "overlay_card_inputs.go", "overlay_card_buttons.go", "overlay_face.go", "overlay_lang.go",
		"overlay_session_row.go", "rewrite_box_view.go", "rewrite_box_preview_view.go", "meeting_overlay.go", "meeting_ask_view.go",
	} {
		src, err := os.ReadFile(file)
		if err != nil {
			t.Fatal(err)
		}
		for i, line := range strings.Split(string(src), "\n") {
			if sized.MatchString(line) && !own.MatchString(line) {
				t.Errorf("%s:%d sizes its text itself; use a card_text.go style: %s", file, i+1, strings.TrimSpace(line))
			}
		}
	}
}
