package main

// The result card: its
// actions in a footer under the text, the main one at the left in green,
// the others at the right, shown while the pointer is on the card; a thin
// line over the footer while the text is being remade (another language,
// a follow-up heard or written); the card settles as soft paper.

import (
	"math"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

// cardMain is the card's main action now: what goes on while it goes on
// (stop the answer, use the transcript, try again),
// else the answer's way out by its target (Replace, Insert; Copy over a
// read-only selection).
func cardMain(card *sessionCardViewState) (key, label string, enabled bool, run func(sessionOverlayActions)) {
	switch {
	case card.CanStopAnswer:
		return "ov-card-stop-answer", i18n.T("Stop"), true, func(a sessionOverlayActions) { a.stopLLM() }
	case card.CanUseTranscript:
		return "ov-card-use-transcript", i18n.T("Use transcript"), true, func(a sessionOverlayActions) { a.skipLLM() }
	case card.CanRetry:
		return "ov-card-retry", i18n.T("Try again"), true, func(a sessionOverlayActions) { a.retryAnswer("") }
	case card.CanRetryPolish:
		return "ov-card-polish-retry", i18n.T("Polish again"), true, func(a sessionOverlayActions) { a.retryPolish() }
	case card.Failed || card.Empty:
		return "", "", false, nil
	case card.ReadOnly:
		return "ov-card-copy", cardCopyLabel(card), card.CanCopy, func(a sessionOverlayActions) { a.copyAnswer() }
	}
	label = i18n.T("Insert")
	if card.Replace {
		label = i18n.T("Replace")
	}
	return "ov-card-insert", label, card.CanInsert, func(a sessionOverlayActions) { a.insertAnswer() }
}

// cardMainKey is the key cap after the main action key, and whether it shows.
// The key shows while it works: Return waits for a Replace, the others bind
// under the pointer (app.cardAwaitsReturn). The card's width reserves the cap
// that shows without the pointer.
func cardMainKey(card *sessionCardViewState, key string, hover bool) (shortcut string, show bool) {
	if key != "ov-card-insert" && key != "ov-card-copy" {
		return "", false
	}
	return card.MainKey, card.MainKey != "" && (hover || card.Replace && key == "ov-card-insert")
}

// cardKeyGap is the room between the main action's words and its key cap.
const cardKeyGap = 6

// cardKeyCapW is the key cap's width around its text.
func cardKeyCapW(text float32) float32 {
	return max(16, float32(math.Ceil(float64(text)))+2*(3+vLineWidth))
}

func cardCopyLabel(card *sessionCardViewState) string {
	if card.Copied {
		return i18n.T("Copied")
	}
	return i18n.T("Copy")
}

// hoverFade is how long what shows under the pointer takes to fade in.
const hoverFade = 160 * time.Millisecond

// cardFooter is the card's last row: the main action at the left; at the
// right Copy (unless it is the main one), Ask (a follow-up), the task and
// the thinking level, hidden until the pointer is on the card (hover); a long
// one always shows them.
func cardFooter(c *ui.Context, card *sessionCardViewState, hover bool, actions sessionOverlayActions, local sessionOverlayLocal, top bool) {
	ui.Row(c.Key("ov-card-foot")).Height(layout.CardFootH).Shrink(0).Margin(layout.CardFootGap, 0, 0, 0).Gap(4).AlignItems(ui.Center).Children(func() {
		key, label, enabled, run := cardMain(card)
		shortcut, showKey := cardMainKey(card, key, hover)
		if run != nil && cardGreen(c.Key(key), label, enabled, shortcut, showKey) {
			run(actions)
		}
		ui.Box(c).Grow(1).MinWidth(0)
		alpha := float32(0)
		if hover || card.Long || card.CanStop || local.Card.langOpen || local.Card.selection != "" {
			alpha = 1
		}
		more := ui.Row(c.Key("ov-card-more")).Gap(4).AlignItems(ui.Center)
		more.Opacity(more.Animate("alpha", alpha, hoverFade)).Children(func() {
			if sessionCardLanguageCapsule(card) {
				cardLanguage(c, card, actions, local, top)
			}
			if !card.Failed && !card.Empty && !card.ReadOnly {
				icon, tip := icons.Copy, card.CopyTooltip
				if card.Copied {
					icon, tip = icons.CopyCheck, i18n.T("Copied")
				}
				if tip == "" {
					tip = cardCopyLabel(card)
				}
				if voiceIconButton(c.Key("ov-card-copy"), cardCopyLabel(card), tip, icon, card.CanCopy) {
					actions.copyAnswer()
				}
			}
			if card.CanStop { // listening to a follow-up
				if cardListening(c) {
					actions.stopSession()
				}
			} else if card.CanFollowUp {
				if cardAsk(c, card, local.Card.selection != "") {
					actions.followUpAnswer("")
				}
			}
			if !card.Failed && !card.Empty && !card.Busy && voiceIconButton(c.Key("ov-card-more-button"), i18n.T("More"), i18n.T("More"), icons.MenuDots, true) {
				actions.toggleResultMenu()
			}
		})
	})
}

// cardAsk is the follow-up's button. With text selected in the card it is
// about that text: the icon turns to the accent and its tooltip says so.
func cardAsk(c *ui.Context, card *sessionCardViewState, selected bool) bool {
	if !selected {
		return voiceIconButton(c.Key("ov-card-continue"), i18n.T("Ask about this"), card.FollowTooltip, icons.VoxtRewrite, true)
	}
	k := tok(c.Theme())
	label := i18n.T("Ask about the selection")
	button := ui.ButtonBase(c.Key("ov-card-continue")).Size(layout.CardBtn, layout.CardBtn).Radius(vRadiusControl).Center().Shrink(0).Label(label).Background(k.Fill)
	return tooltip(c, button, label).Children(func() {
		ui.Icon(c, icons.VoxtRewrite.Linear).Size(layout.CardBtnIcon, layout.CardBtnIcon).TextColor(k.AccentInk)
	}).Clicked()
}

// cardListening is Ask's button while it listens: solid green, and a click ends it.
func cardListening(c *ui.Context) bool {
	k := tok(c.Theme())
	button := ui.ButtonBase(c.Key("ov-card-stop")).Size(layout.CardBtn, layout.CardBtn).Radius(vRadiusControl).Center().Shrink(0).Label(i18n.T("Done")).Background(k.Accent)
	if button.Hovered() {
		button.Background(k.AccentHover)
	}
	return tooltip(c, button, i18n.T("Done")).Children(func() {
		ui.Icon(c, icons.VoxtRewrite.Linear).Size(layout.CardBtnIcon, layout.CardBtnIcon).TextColor(k.OnAccent)
	}).Clicked()
}

// cardGreen is the card's main action: green, its words on it, a control's
// corner; dimmed while it cannot be used. Its key cap opens and fades in
// after them as showKey turns on.
func cardGreen(c *ui.Context, label string, enabled bool, shortcut string, showKey bool) bool {
	k := tok(c.Theme())
	button := ui.ButtonBase(c).Height(layout.CardFootH).Padding(0, 12).Radius(8).Center().Shrink(0).Label(label).Disabled(!enabled)
	fill, ink := k.Accent, k.OnAccent
	switch {
	case !enabled:
		button.Opacity(0.45)
	case button.Hovered():
		fill = k.AccentHover
	}
	button.Background(fill)
	target := float32(0)
	if showKey && shortcut != "" {
		target = 1
	}
	shown := button.Animate("key", target, hoverFade)
	return button.Children(func() {
		ui.Row(c).AlignItems(ui.Center).Children(func() {
			ui.Text(c, label).FontSize(13).FontWeight(500).TextColor(ink).SingleLine()
			if shown > 0 {
				text, _ := c.MeasureText(0, ui.Span{Text: shortcut, Size: 10, Weight: 500})
				width := cardKeyCapW(text)
				ui.Row(c.Key("key")).Width((cardKeyGap + width) * shown).Justify(ui.End).Clip().Opacity(shown).Children(func() {
					ui.Box(c).Height(16).Width(width).Shrink(0).Center().Radius(4).Border(vLineWidth, ink.Alpha(.45)).Children(func() {
						ui.Text(c, shortcut).FontSize(10).FontWeight(500).TextColor(ink.Alpha(.85)).SingleLine()
					})
				})
			}
		})
	}).Clicked()
}

// cardLine is the card's thin line, under its text over the footer, while
// the text is being remade: listening to a follow-up, writing one, or
// translating into another language; nothing otherwise.
func cardLine(c *ui.Context, card *sessionCardViewState, w float32, animation sessionOverlayAnimation) {
	line := thinLine{Mode: lineThink, Epoch: c.Now().Add(-secondsDuration(animation.Phase)), Motion: animation.Motion}
	switch {
	case card.Recording:
		level := 0.0
		if card.Heard {
			for _, v := range card.Levels[len(card.Levels)-3:] {
				level = max(level, v)
			}
		}
		line.Mode, line.Level = lineListen, level
	case card.Busy || card.Writing:
	default:
		return
	}
	drawThinLine(c, "ov-card-line", w, line).Absolute().Left(layout.CardPadX - layout.Border).
		Bottom(layout.CardPadY - layout.Border + layout.CardFootH + layout.CardFootGap/2)
}

// voiceIconButton is an icon button on a voice card: the bare icon
// at .70, the ink under the pointer, a control's corner;
// dimmed while it cannot be used. cardIconButton stays the meeting
// card's and the task panel's.
func voiceIconButton(c *ui.Context, label, tip string, icon icons.Icon, enabled bool) bool {
	k := tok(c.Theme())
	button := ui.ButtonBase(c).Size(layout.CardBtn, layout.CardBtn).Radius(vRadiusControl).Center().Shrink(0).Label(label).Disabled(!enabled)
	if tip == "" {
		tip = label
	}
	tooltip(c, button, tip)
	if enabled && button.Hovered() {
		button.Background(k.Fill)
	}
	ink := k.Text70
	if !enabled {
		ink = k.Text3
	}
	return button.Children(func() {
		ui.Icon(c, icon.Linear).Size(layout.CardBtnIcon, layout.CardBtnIcon).TextColor(ink)
	}).Clicked()
}
