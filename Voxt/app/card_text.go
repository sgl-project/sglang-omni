package main

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

// The floating cards' text styles: the answer and Rewrite cards, the pill,
// the meeting cards and the language menu draw their words with these, so
// one kind of text looks the same on every card.

// cardTitle is a card's name in its header ("Rewrite", "Translate").
func cardTitle(c *ui.Context, s string) ui.Element {
	return ui.Text(c, s).FontSize(layout.CardTitleSize).FontWeight(600).TextColor(ovInk(c, 1))
}

// cardHead is a small face's name (the pill's, the meeting card's).
func cardHead(c *ui.Context, s string) ui.Element {
	return ui.Text(c, s).FontSize(layout.CardHeadSize).FontWeight(500).TextColor(ovText(c))
}

// cardNote is a line about the card's content: a status, a subtitle, a label.
func cardNote(c *ui.Context, s string) ui.Element {
	return ui.Text(c, s).FontSize(layout.CardNoteSize).TextColor(ovText2(c))
}

// cardHint is the smallest line: a count, a size, a hint under a row.
func cardHint(c *ui.Context, s string) ui.Element {
	return ui.Text(c, s).FontSize(layout.CardHintSize).TextColor(ovText2(c))
}

// cardRow is a menu's row (a language, a meeting card's menu item).
func cardRow(c *ui.Context, s string) ui.Element {
	return ui.Text(c, s).FontSize(layout.CardRowSize).TextColor(ovInk(c, 0.92))
}

// cardLabel is a small bold word in its ink: a button's (Insert, Copy, Send),
// a chip's, a section's.
func cardLabel(c *ui.Context, s string, ink ui.Color) ui.Element {
	return ui.Text(c, s).FontSize(layout.CardHintSize).FontWeight(600).TextColor(ink)
}

// cardTranslation emphasizes the translated line below the original.
func cardTranslation(c *ui.Context, s string) ui.Element {
	return ui.Text(c, s).FontSize(meetingOvTranslationSize).TextColor(ovText(c))
}
