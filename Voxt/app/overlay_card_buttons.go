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

// cardMark is a card header's icon on its badge, as the pill and the
// meeting card show theirs: the answer card's and the Rewrite card's.
func cardMark(context *ui.Context, icon icons.Icon, label string, alpha float32) {
	ui.Box(context).Size(layout.CardIcon, layout.CardIcon).Shrink(0).Center().Children(func() {
		ovBadge(context, layout.CardIcon, layout.CardIcon, cardBadgeD)
		ui.Icon(context, icon.Bold).Size(layout.CardIcon, layout.CardIcon).TextColor(tok(context.Theme()).OverlayMark).Opacity(alpha).Shrink(0).Label(label)
	})
}

func cardIconButton(context *ui.Context, label, tip string, icon icons.Icon, enabled bool) bool {
	button := ui.ButtonBase(context).Size(layout.CardBtn, layout.CardBtn).Radius(layout.CardBtn / 2).Center().Shrink(0).Label(label).Disabled(!enabled)
	if tip != "" {
		button.Tooltip(tip)
	}
	hover := enabled && button.Hovered()
	light := ovLight(context)
	background, line := ovInk(context, 0.08), ovInk(context, 0)
	switch {
	case light && hover:
		background = ovInk(context, 0.07)
	case light:
		// note (luojiaxuan): The light face's icon buttons are bare grey icons until hovered.
		background = ui.Transparent
	case !enabled:
		background = ovInk(context, 0.04)
	case hover:
		background, line = ovInk(context, 0.16), ovInk(context, 0.18)
	}
	button.Background(background).Border(1, line)
	alpha := float32(0.92)
	if light {
		alpha = 0.62
	}
	if !enabled {
		alpha *= 0.42
	}
	return button.Children(func() {
		ui.Icon(context, icon.Linear).Size(layout.CardBtnIcon, layout.CardBtnIcon).TextColor(ovInk(context, alpha))
	}).Clicked()
}

// note (luojiaxuan): cardPrimary is the capsule of a view's one forward action (Continue,
// Use transcript, Done, Send): filled with the accent on the light face,
// cardCapsule on the dark one and while it cannot be used.
func cardPrimary(context *ui.Context, label, tip string, enabled bool) bool {
	if !ovLight(context) || !enabled {
		return cardCapsule(context, label, tip, enabled)
	}
	theme := context.Theme()
	button := ui.ButtonBase(context).Height(layout.CardBtn).Padding(0, 10-layout.Border).Radius(layout.CardBtn / 2).Center().Shrink(0).Label(label)
	if tip != "" {
		button.Tooltip(tip)
	}
	fill := theme.Accent
	if button.Hovered() {
		fill = theme.AccentHover
	}
	button.Background(fill).Border(1, fill)
	return button.Children(func() {
		cardLabel(context, label, theme.AccentText).SingleLine()
	}).Clicked()
}

// cardCapsule is a card's other capsules; dimmed while it cannot be used
// (Send with nothing to send), so a card keeps its shape.
func cardCapsule(context *ui.Context, label, tip string, enabled bool) bool {
	return cardCapsuleWithIcon(context, label, tip, enabled, nil)
}

func cardCapsuleWithIcon(context *ui.Context, label, tip string, enabled bool, icon *icons.Icon) bool {
	button := ui.ButtonBase(context).Height(layout.CardBtn).Padding(0, 10-layout.Border).Radius(layout.CardBtn / 2).Center().Shrink(0).Label(label).Disabled(!enabled)
	if tip != "" {
		button.Tooltip(tip)
	}
	background, line, alpha := ovInk(context, 0.08), ovInk(context, 0.1), float32(0.94)
	switch {
	case !enabled:
		background, line, alpha = ovInk(context, 0.04), ovInk(context, 0), 0.42*0.94
	case button.Hovered():
		background, line = ovInk(context, 0.16), ovInk(context, 0.18)
	}
	button.Background(background).Border(1, line)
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
	open := local.Card.langOpen && !local.Card.thinkMenu && card.CanLanguage
	button := ui.ButtonBase(context.Key("ov-card-lang")).Label(i18n.T("Translate into")).Disabled(!card.CanLanguage).Checked(open)
	alpha := float32(1)
	if !card.CanLanguage && !card.Busy {
		alpha = 0.6
	}
	if cardMenuCapsule(context, button, card.LanguageLabel, open, open && !top, card.CanLanguage, alpha).Clicked() {
		actions.toggleLangMenu()
	}
}

// cardMenuCapsule is a card's menu button, in button (a ButtonBase): the answer
// card's language and the meeting card's mode look alike. up: its menu is
// open below it.
func cardMenuCapsule(c *ui.Context, button ui.Element, label string, open, up, enabled bool, alpha float32) ui.Element {
	line, background := ovInk(c, 0.12), ovInk(c, 0.08)
	switch {
	case open:
		line, background = tok(c.Theme()).Accent.Alpha(0.5), ovInk(c, 0.14)
	case enabled && button.Hovered():
		line = tok(c.Theme()).Accent.Alpha(0.28)
	}
	button.Height(layout.CardBtn).Padding(0, 10-layout.Border).Radius(layout.CardBtn/2).Shrink(0).Background(background).Border(1, line)
	chevron := icons.AltArrowDown
	if up {
		chevron = icons.AltArrowUp
	}
	return button.Children(func() {
		ui.Row(c).Gap(6).AlignItems(ui.Center).Children(func() {
			cardLabel(c, label, ovInk(c, 0.92*alpha)).SingleLine().Ellipsis("…").MaxWidth(layout.CardLangMaxW).MinWidth(0)
			ui.Icon(c, chevron.Bold).Size(10, 10).TextColor(ovInk(c, 0.72*alpha)).Shrink(0)
		})
	})
}
