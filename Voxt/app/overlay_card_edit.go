package main

// The answer in a card is edited where it is: a click in its text makes it
// a field, which Escape or a click elsewhere ends. What is selected in it
// goes with a follow-up ("About the selection", overlay_card_footer.go).

import (
	"strings"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

// cardTextEditable says whether block, the card's last, is a finished answer.
func cardTextEditable(card *sessionCardViewState, block sessionCardBlock, index int) bool {
	return index == sessionCardBlockCount(card)-1 && !block.User && !block.Live && !card.Failed && !card.Busy && !card.Writing && !card.Recording &&
		(block.Kind == sessionCardBody || block.Kind == sessionCardBubble) && block.Text != ""
}

// pressSettles is how long a press on formatted text waits to become a
// selection before it is a click.
const pressSettles = 200 * time.Millisecond

// cardAnswerText is the answer as draw shows it, or its field.
func cardAnswerText(c *ui.Context, card *sessionCardViewState, block sessionCardBlock, index int, size float32, font string, actions sessionOverlayActions, local sessionOverlayLocal, draw func() ui.Element) {
	if local.Card.editing && index == sessionCardBlockCount(card)-1 && !block.User {
		cardAnswerField(c, size, font, actions, local.Card, card.Kind == "translate")
		return
	}
	box := ui.Column(c.Key("answer-text").Key(index)).MinWidth(0)
	editable := cardTextEditable(card, block, index)
	if editable {
		box.Cursor(ui.CursorText)
	}
	var text ui.Element
	box.Children(func() { text = draw() })
	selected := selectedText(text)
	if selected != "" {
		local.Card.selection = selected
	}
	if !editable {
		return
	}
	clicked := text.Clicked() || box.Clicked()
	// Formatted text keeps its paragraphs' clicks to itself: there the press
	// shows as the focus, and as a click once it has not become a selection.
	switch {
	case !text.Valid() || !text.FocusWithin() || selected != "":
		local.Card.pressedAt = time.Time{}
	case local.Card.pressedAt.IsZero():
		local.Card.pressedAt = c.Now()
		c.After(pressSettles)
	case c.Now().Sub(local.Card.pressedAt) >= pressSettles:
		clicked = true
	default:
		c.After(pressSettles)
	}
	if clicked && selected == "" {
		local.Card.draft, local.Card.editFocused, local.Card.editDone, local.Card.pressedAt = block.Text, false, false, time.Time{}
		actions.editAnswer(block.Text, true)
	}
}

func cardAnswerField(c *ui.Context, size float32, font string, actions sessionOverlayActions, local *answerCardUI, closeOnEscape bool) {
	if local.closeAfterEscape {
		local.closeAfterEscape = false
		actions.closeAnswer()
		return
	}
	field := readingFont(ui.TextAreaBase(c.Key("answer-field"), &local.draft).Label(i18n.T("Edit the answer")).Lines(1, 200).
		FontSize(size).TextColor(ovCardText(c)).AutoFocus(), font)
	field.OnTextKey(func(key ui.TextKey) bool {
		if key.Key != ui.KeyEscape {
			return false
		}
		if closeOnEscape {
			// AppKit finishes interpretKeyEvents after this callback. Moving the
			// focus now would let that Escape reach the restored Rewrite draft.
			local.closeAfterEscape = true
			c.After(0)
			return true
		}
		local.editDone = true
		return true
	})
	focused := field.Focused()
	if local.editFocused && !focused {
		local.editDone = true
	}
	local.editFocused = focused
	if field.Changed() || local.editDone {
		actions.editAnswer(local.draft, !local.editDone)
	}
}

// selectedText is what is selected in text's paragraphs, a line each.
func selectedText(text ui.Element) string {
	if !text.Valid() {
		return ""
	}
	var parts []string
	for _, part := range text.SelectedTexts() {
		if runes := []rune(part.Text); part.Start < part.End && part.End <= len(runes) {
			parts = append(parts, string(runes[part.Start:part.End]))
		}
	}
	return strings.TrimSpace(strings.Join(parts, "\n"))
}

// cardSelectionChip says that a follow-up is about the text selected.
func cardSelectionChip(c *ui.Context, local *answerCardUI) {
	if local.selection == "" {
		return
	}
	k := tok(c.Theme())
	ui.Box(c.Key("card-selection")).Height(20).Padding(0, 7).Radius(vRadiusKey).Background(k.Fill).Center().Shrink(0).Children(func() {
		ui.Text(c, i18n.T("About the selection")).FontSize(layout.HintSize).TextColor(k.Text70).SingleLine()
	})
}
