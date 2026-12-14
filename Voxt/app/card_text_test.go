package main

import (
	"fmt"
	"os"
	"regexp"
	"strings"
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/egoist/mygo/ui/markdown"
)

// TestCardsShareTextStyles: the floating cards draw a title, a head, a note,
// a hint, a label or a menu row with card_text.go's styles, so the same kind
// of text looks the same on each card. The meeting-detected card's 12.5 and
// 13 point titles and the Rewrite card's 12 point Send stood apart before.
// A line with its own colour (a warning, a timer, the quoted selection)
// keeps its own style.
func TestCardsShareTextStyles(t *testing.T) {
	// A plain name catches a size handed in as a variable (size, 11 at the call).
	sized := regexp.MustCompile(`FontSize\((\d+(\.\d+)?|[a-z]\w*)\)`)
	own := regexp.MustCompile(`monospace|tnum|mtWarn|Danger|ovCardText|block\.Quote|row\.Who`)
	for _, file := range []string{
		"overlay_card_view.go", "overlay_card_inputs.go", "overlay_card_buttons.go", "overlay_face.go", "overlay_lang.go",
		"overlay_session_row.go", "rewrite_box_view.go", "rewrite_box_preview_view.go", "meeting_overlay.go", "meeting_ask_view.go",
	} {
		src, err := os.ReadFile("app/" + file)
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
// card drew its mode as a white capsule of its own, and Send was a copy of
// cardPrimary in rewrite_box_view.go.
func TestCardsShareCapsules(t *testing.T) {
	capsule := regexp.MustCompile(`Radius\(layout\.CardBtn / 2\)`)
	shape := regexp.MustCompile(`Padding\(0, 10-layout\.Border\)|Size\(layout\.CardBtn, layout\.CardBtn\)`)
	for _, file := range []string{"overlay_card_buttons.go", "rewrite_box_view.go", "meeting_overlay.go", "meeting_ask_view.go", "overlay_face.go", "overlay_card_view.go"} {
		src, err := os.ReadFile("app/" + file)
		if err != nil {
			t.Fatal(err)
		}
		for i, line := range strings.Split(string(src), "\n") {
			if !capsule.MatchString(line) {
				continue
			}
			if file != "overlay_card_buttons.go" {
				t.Errorf("%s:%d draws a capsule of its own; use overlay_card_buttons.go's: %s", file, i+1, strings.TrimSpace(line))
			} else if !shape.MatchString(line) {
				t.Errorf("%s:%d: a capsule with another inset: %s", file, i+1, strings.TrimSpace(line))
			}
		}
	}
}

// TestCardsShareIconButtons: a card's round icon buttons come from
// cardIconButton. The meeting overlay drew Pause, End, More and Collapse as
// squares with corners of 6 of its own.
func TestCardsShareIconButtons(t *testing.T) {
	button := regexp.MustCompile(`Size\(layout\.CardBtn, layout\.CardBtn\)`)
	for _, file := range []string{"rewrite_box_view.go", "meeting_overlay.go", "meeting_ask_view.go", "overlay_face.go", "overlay_card_view.go", "overlay_lang.go"} {
		src, err := os.ReadFile("app/" + file)
		if err != nil {
			t.Fatal(err)
		}
		for i, line := range strings.Split(string(src), "\n") {
			if button.MatchString(line) {
				t.Errorf("%s:%d draws an icon button of its own; use cardIconButton: %s", file, i+1, strings.TrimSpace(line))
			}
		}
	}
}

// TestCardsShareTheirMark: the answer and Rewrite cards draw their header's
// icon with cardMark, on the badge the pill and the meeting card have. The
// Rewrite card's icon had no badge on the light face.
func TestCardsShareTheirMark(t *testing.T) {
	for _, file := range []string{"overlay_card_view.go", "rewrite_box_view.go"} {
		src, err := os.ReadFile("app/" + file)
		if err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(string(src), "cardMark(") || strings.Contains(string(src), ".Size(layout.CardIcon, layout.CardIcon).TextColor(") {
			t.Errorf("%s draws its header's icon itself; use cardMark", file)
		}
	}
}

// TestCardMarkdownMatchesItsPage: the answer card's page (preview.css)
// spaces its lines, blocks, lists and headings as the native Markdown the
// Rewrite card shows its answers in, so an answer reads the same on both. The
// page had 1.55 lines and .8em blocks to the native 1.5 and .75.
func TestCardMarkdownMatchesItsPage(t *testing.T) {
	src, err := os.ReadFile("internal/transcriptpreview/preview.css")
	if err != nil {
		t.Fatal(err)
	}
	th := markdown.DefaultTheme(&ui.Theme{})
	h := th.Headings
	for _, want := range []string{
		fmt.Sprintf("font: 1rem/%g ", th.LineHeight),
		fmt.Sprintf(".math.display { margin: %srem 0; }", em(th.BlockSpacing)),
		fmt.Sprintf("li + li { margin-top: %sem; }", em(th.ItemSpacing)),
		fmt.Sprintf("padding-inline-start: %gem;", th.ListIndent),
		fmt.Sprintf("h6 { margin: %grem 0 %srem;", h[0].Top, em(h[0].Bottom)),
		fmt.Sprintf("h1 { font-size: %gem; font-weight: %d; }", h[0].Size, h[0].Weight),
		fmt.Sprintf("h2 { font-size: %gem; font-weight: %d; }", h[1].Size, h[1].Weight),
		fmt.Sprintf("h3 { font-size: %gem; }", h[2].Size),
		fmt.Sprintf("h5 { font-size: %sem; }", em(h[4].Size)),
	} {
		if !strings.Contains(string(src), want) {
			t.Errorf("preview.css has no %q, as the card's native Markdown has", want)
		}
	}
}

// em writes v as the CSS does: .75, not 0.75.
func em(v float32) string { return strings.TrimPrefix(fmt.Sprintf("%g", v), "0") }

// TestCardsShareTheirMenuRow: every card's menu (the language, the thinking,
// the meeting card's modes and More, the Rewrite card's Add) draws its rows
// with overlay_lang.go's menuRow. The meeting cards had a copy of their own.
func TestCardsShareTheirMenuRow(t *testing.T) {
	row := regexp.MustCompile(`(?m)^func \w*[mM]enuRow\(`)
	for _, file := range []string{"overlay_lang.go", "overlay_think.go", "meeting_overlay.go", "meeting_ask_view.go", "rewrite_box_view.go"} {
		src, err := os.ReadFile("app/" + file)
		if err != nil {
			t.Fatal(err)
		}
		if n := len(row.FindAll(src, -1)); n != 0 && (file != "overlay_lang.go" || n != 1) {
			t.Errorf("%s draws a menu row of its own; use overlay_lang.go's menuRow", file)
		}
	}
}
