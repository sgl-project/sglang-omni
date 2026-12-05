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

// TestCardsShareCapsules: a card's capsule buttons (Continue, Copy, Send, the
// answer card's language, the meeting card's mode) are drawn in
// overlay_card_buttons.go, with one height, corner and inset. The meeting
// card drew its mode as a white capsule of its own, and Send was wider.
func TestCardsShareCapsules(t *testing.T) {
	capsule := regexp.MustCompile(`Radius\(layout\.CardBtn / 2\)`)
	shape := regexp.MustCompile(`Padding\(0, 10-layout\.Border\)|Size\(layout\.CardBtn, layout\.CardBtn\)`)
	for _, file := range []string{"overlay_card_buttons.go", "rewrite_box_view.go", "meeting_overlay.go", "meeting_ask_view.go", "overlay_face.go", "overlay_card_view.go"} {
		src, err := os.ReadFile(file)
		if err != nil {
			t.Fatal(err)
		}
		for i, line := range strings.Split(string(src), "\n") {
			if !capsule.MatchString(line) {
				continue
			}
			if file != "overlay_card_buttons.go" && file != "rewrite_box_view.go" {
				t.Errorf("%s:%d draws a capsule of its own; use overlay_card_buttons.go's: %s", file, i+1, strings.TrimSpace(line))
			} else if !shape.MatchString(line) {
				t.Errorf("%s:%d: a capsule with another inset: %s", file, i+1, strings.TrimSpace(line))
			}
		}
	}
}
