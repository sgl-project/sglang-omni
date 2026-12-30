package main

// The session language/thinking menu's widget tree. Native window placement
// and provider/menu projection live in session_overlay_menu.go and its state file.

import (
	"github.com/egoist/mygo"
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

const (
	ovLangW    = 200
	ovLangRowH = 30
	// ovMenuHintRowH is a row with a line under its name (menuRow).
	ovMenuHintRowH = 40
	ovLangPad      = 6
	ovLangMaxH     = 336
	ovLangGap      = 6
	ovLangRadius   = 12
)

func sessionLanguageMenuHeight(rows int) int {
	return min(rows*ovLangRowH+2*ovLangPad, ovLangMaxH)
}

func sessionLanguageMenuFrame(card mygo.Rectangle, top bool, rows int) mygo.Rectangle {
	faceX, faceY := card.X+layout.Pad, card.Y+layout.Pad
	capsuleRight := faceX + card.Width - 2*layout.Pad - layout.CardPadX - 3*layout.CardBtn - 3*layout.CardHeadGap
	height := sessionLanguageMenuHeight(rows)
	x := capsuleRight - ovLangW
	y := faceY - ovLangGap - height
	if top {
		y = faceY + card.Height - 2*layout.Pad + ovLangGap
	}
	return mygo.Rectangle{X: x - layout.Pad, Y: y - layout.Pad, Width: ovLangW + 2*layout.Pad, Height: height + 2*layout.Pad}
}

func thinkMenuFrame(language mygo.Rectangle, top bool, rows int) mygo.Rectangle {
	height := min(rows*ovLangRowH+2*ovLangPad, ovLangMaxH) + 2*layout.Pad
	if !top {
		language.Y += language.Height - height
	}
	language.Height = height
	return language
}

func pillMenuFrame(pill mygo.Rectangle, top bool, rows int) mygo.Rectangle {
	height := min(rows*ovLangRowH+2*ovLangPad, ovLangMaxH)
	x := pill.X + pill.Width - layout.Pad - ovLangW
	y := pill.Y + layout.Pad - ovLangGap - height
	if top {
		y = pill.Y + pill.Height - layout.Pad + ovLangGap
	}
	return mygo.Rectangle{X: x - layout.Pad, Y: y - layout.Pad, Width: ovLangW + 2*layout.Pad, Height: height + 2*layout.Pad}
}

func sessionLanguageMenuContent(state func() sessionMenuViewState, palette func() string, dark func() bool, actions sessionOverlayActions, local *sessionOverlayLocalUI) func(*ui.Context) {
	return sessionLanguageMenuContentWithBackground(state, func() (string, string) { return palette(), "" }, dark, actions, local)
}

func sessionLanguageMenuContentWithBackground(state func() sessionMenuViewState, palette func() (string, string), dark func() bool, actions sessionOverlayActions, local *sessionOverlayLocalUI) func(*ui.Context) {
	return func(context *ui.Context) {
		accent, background := palette()
		sessionLanguageMenuViewWithBackground(context, state(), accent, background, dark(), actions, local)
	}
}

func sessionLanguageMenuView(context *ui.Context, state sessionMenuViewState, palette string, dark bool, actions sessionOverlayActions, local *sessionOverlayLocalUI) {
	sessionLanguageMenuViewWithBackground(context, state, palette, "", dark, actions, local)
}

func sessionLanguageMenuViewWithBackground(context *ui.Context, state sessionMenuViewState, palette, background string, dark bool, actions sessionOverlayActions, local *sessionOverlayLocalUI) {
	context.SetTheme(overlayThemeColors(palette, background, dark, false))
	defer context.Root().Background(ui.Transparent)
	k := tok(context.Theme())
	ui.Column(context).Fill().Padding(layout.Pad).Children(func() {
		ui.Column(context.Key("ov-lang-face")).Fill().Radius(ovLangRadius).Background(k.Pop).Border(layout.Border, ui.Color{}).
			Shadow(0, 0, 0, hairline, k.PopLine).Shadow(0, layout.ShadowY, layout.ShadowBlur, 0, k.Shade(.5)).
			Label(state.Label).Children(func() {
			ui.Scroll(context.Key("ov-lang-scroll")).Fill().TrackScroll(&local.langScroll).Children(func() {
				ui.Column(context).Padding(ovLangPad - layout.Border).Children(func() {
					if state.Kind == sessionMenuResult {
						for index, option := range state.Options {
							if menuRow(context.Key(index), option.Label, "", false, false) {
								actions.toggleResultMenu()
								switch option.Label {
								case i18n.T("Save as note"):
									actions.saveAnswerNote()
								case i18n.T("Add a word to Dictionary…"):
									actions.addWordFromCard()
								case i18n.T("Thinking level"):
									actions.toggleThinkMenu()
								case i18n.T("Hand to DeepSeek Harness"):
									actions.answerToTask()
								case i18n.T("Clear all sessions…"):
									actions.askClearSessions()
								case i18n.T("Reset position"):
									actions.resetVoicePlace()
								}
							}
						}
						return
					}
					if state.Kind != sessionMenuLanguage {
						thinkMenuView(context, state.Options, actions)
						return
					}
					for _, option := range state.Options {
						if menuRow(context.Key("ov-lang-"+option.Language), option.Label, "", option.Selected, false) {
							actions.chooseLanguage(option.Language)
						}
					}
				})
			})
		})
	})
}

// placeMenu is the menu of what drags the voice panel.
func placeMenu(reset func()) func(*ui.Menu) {
	return func(menu *ui.Menu) {
		if menu.Item(i18n.T("Reset position")).Chosen() {
			reset()
		}
	}
}

// menuRow is a row of a card's menu (the language, the thinking, the
// meeting card's modes and More, the Rewrite card's Add), with the line
// under it that hint is, if any; danger: it discards something.
func menuRow(context *ui.Context, name, hint string, chosen, danger bool) bool {
	height := float32(ovLangRowH)
	if hint != "" {
		height = ovMenuHintRowH
	}
	button := ui.ButtonBase(context).Height(height).Padding(0, 10).Radius(8).Shrink(0).Label(name).Checked(chosen)
	if button.Hovered() {
		button.Background(tok(context.Theme()).AccentSoft)
	}
	return button.Children(func() {
		ui.Row(context).Fill().Gap(8).AlignItems(ui.Center).Children(func() {
			ui.Column(context).Grow(1).MinWidth(0).Gap(1).Children(func() {
				row := cardRow(context, name).SingleLine().Ellipsis("…")
				if danger {
					row.TextColor(tok(context.Theme()).Danger)
				}
				if hint != "" {
					cardHint(context, hint).SingleLine().Ellipsis("…")
				}
			})
			if chosen {
				ui.Icon(context, icons.Check.Linear).Size(14, 14).TextColor(tok(context.Theme()).Accent).Shrink(0)
			}
		})
	}).Clicked()
}
