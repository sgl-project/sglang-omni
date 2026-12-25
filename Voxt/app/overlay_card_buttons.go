package main

// note (luojiaxuan): The answer card's buttons: icon buttons, capsules and the
// translation's language capsule.

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

// note (luojiaxuan): cardBadgeD is the light face's disc behind the card's icon.
const cardBadgeD = layout.CardHeadH + 4

func cardIconButton(context *ui.Context, label, tip string, icon icons.Icon, enabled bool) bool {
	button := ui.ButtonBase(context).Size(layout.CardBtn, layout.CardBtn).Radius(layout.CardBtn / 2).Center().Shrink(0).Label(label).Disabled(!enabled)
	if tip == "" {
		tip = label
	}
	tooltip(context, button, tip)
	k := tok(context.Theme())
	ink := k.Text70
	switch {
	case !enabled:
		ink = ink.Alpha(0.4)
	case button.Hovered():
		ink = k.Ink(1)
	}
	if enabled {
		buttonFace(button, ui.Color{}, k.Fill, k.Pressed)
	}
	return button.Children(func() {
		ui.Icon(context, icon.Linear).Size(layout.CardBtnIcon, layout.CardBtnIcon).TextColor(ink)
	}).Clicked()
}

// note (luojiaxuan): cardPrimary is the capsule of a view's one forward action (Continue,
// Use transcript, Done, Send): filled with the accent, cardCapsule while it
// cannot be used.
func cardPrimary(context *ui.Context, label string, enabled bool) bool {
	if !enabled {
		return cardCapsule(context, label, enabled)
	}
	theme := context.Theme()
	button := ui.ButtonBase(context).Height(layout.CardBtn).Padding(0, 10-layout.Border).Radius(layout.CardBtn / 2).Center().Shrink(0).Label(label)
	buttonFace(button, theme.Accent, theme.AccentHover, theme.AccentPressed).Border(1, ui.Color{})
	return button.Children(func() {
		cardLabel(context, label, theme.AccentText).SingleLine()
	}).Clicked()
}

// cardCapsule is a card's other capsules; dimmed while it cannot be used
// (Send with nothing to send), so a card keeps its shape.
func cardCapsule(context *ui.Context, label string, enabled bool) bool {
	return cardCapsuleWithIcon(context, label, enabled, nil)
}

func cardCapsuleWithIcon(context *ui.Context, label string, enabled bool, icon *icons.Icon) bool {
	button := ui.ButtonBase(context).Height(layout.CardBtn).Padding(0, 10-layout.Border).Radius(layout.CardBtn / 2).Center().Shrink(0).Label(label).Disabled(!enabled)
	alpha := float32(0.88)
	if enabled {
		buttonFace(button, ovInk(context, 0.10), ovInk(context, 0.14), ovInk(context, 0.20))
	} else {
		button.Background(ovInk(context, 0.04))
		alpha *= 0.4
	}
	button.Border(layout.Border, ui.Color{})
	return button.Children(func() {
		ink := ovInk(context, alpha)
		if icon != nil {
			ui.Row(context).Gap(4).AlignItems(ui.Center).Children(func() {
				ui.Icon(context, icon.Linear).Size(layout.CardBtnIcon, layout.CardBtnIcon).TextColor(ink)
				cardLabel(context, label, ink).SingleLine()
			})
		} else {
			cardLabel(context, label, ink).SingleLine()
		}
	}).Clicked()
}

func cardLanguage(context *ui.Context, card *sessionCardViewState, actions sessionOverlayActions, local sessionOverlayLocal, top bool) {
	open := local.Card.langOpen && !local.Card.thinkMenu && !local.Card.resultMenu && !local.Card.pillMenu && card.CanLanguage
	button := ui.ButtonBase(context.Key("ov-card-lang")).Label(i18n.T("Translate into")).Disabled(!card.CanLanguage).Checked(open)
	alpha := float32(1)
	if !card.CanLanguage && !card.Busy {
		alpha = 0.6
	}
	tooltip(context, button, withKeys(i18n.T("Translate into"), "L"))
	if cardMenuCapsule(context, button, card.LanguageLabel, open, open && !top, card.CanLanguage, alpha, local.Card.keys && card.CanLanguage).Clicked() {
		actions.toggleLangMenu()
	}
}

// cardMenuCapsule is a card's menu button, in button (a ButtonBase): the answer
// card's language and the meeting card's mode look alike. up: its menu is
// open below it.
func cardMenuCapsule(c *ui.Context, button ui.Element, label string, open, up, enabled bool, alpha float32, keys bool) ui.Element {
	background := ovInk(c, 0.10)
	if open || enabled && button.Hovered() {
		background = ovInk(c, 0.14)
	}
	button.Height(layout.CardBtn).Padding(0, 10-layout.Border).Radius(layout.CardBtn/2).Shrink(0).Background(background).Border(layout.Border, ui.Color{})
	chevron := icons.AltArrowDown
	if up {
		chevron = icons.AltArrowUp
	}
	return button.Children(func() {
		ui.Row(c).Gap(6).AlignItems(ui.Center).Children(func() {
			cardLabel(c, label, ovInk(c, 0.88*alpha)).SingleLine().Ellipsis("…").MaxWidth(layout.CardLangMaxW).MinWidth(0)
			ui.Icon(c, chevron.Bold).Size(10, 10).TextColor(ovInk(c, 0.50*alpha)).Shrink(0)
		})
		cardKeyCap(c, keys, "L")
	})
}
