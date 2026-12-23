package main

// Meeting overlay rendering. Native window ownership lives in meeting_overlay_window.go.

import (
	"github.com/egoist/mygo"
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

// meetingTimeW is the least room the meeting's elapsed time keeps ("0:00"
// at 12 pt), so the controls do not move as it ticks.
const meetingTimeW = 30

type meetingOverlayLocalUI struct {
	collapsed    bool
	list         ui.ListState
	menu         meetingMenu
	targetScroll ui.ScrollState
	abandon      bool
	// endAsk: the overlay's End button asks first; it sits next to Pause
	// (11-25: the user asked for it). Meetings and the menu bar end at
	// once, as the end card's End recording does: there it was chosen.
	endAsk bool
	// endBelow: End's bubble goes below the face (high on the screen),
	// else above it.
	endBelow bool
	resizing bool
	// captionHover: the pointer is over the caption band, which then shows
	// its controls above the captions.
	captionHover bool
}

type meetingOverlayAnimation struct {
	motion bool
	phase  float64
}

type meetingOverlayFaceStyle struct {
	radius  float32
	alpha   float32
	palette string
	font    string
	dark    bool // note (luojiaxuan): settings.Overlay.Dark
}

func meetingOverlayContent(
	state func() meetingOverlayViewState,
	model func() meetingOverlayModel,
	actions meetingOverlayActions,
	local *meetingOverlayLocalUI,
	animation func() meetingOverlayAnimation,
	style func() meetingOverlayFaceStyle,
) mygo.Content {
	return hudContent(func(c *ui.Context) {
		meetingOverlayView(c, state(), model(), actions, local, animation(), style())
	})
}

func meetingOverlayView(
	c *ui.Context,
	state meetingOverlayViewState,
	model meetingOverlayModel,
	actions meetingOverlayActions,
	local *meetingOverlayLocalUI,
	animation meetingOverlayAnimation,
	style meetingOverlayFaceStyle,
) {
	c.SetTheme(overlayTheme(style.palette, style.dark))
	defer c.Root().Background(ui.Transparent)
	if !animation.motion {
		c.DisableAnimations()
	} else if model.ShowFinishing {
		c.After(layout.Tick)
	}
	ui.Column(c).Fill().Padding(layout.Pad).Children(func() {
		if model.EndAsk && !local.endBelow {
			meetingEndBubble(c, actions, style, model.ShowExpanded, true)
		}
		face := faceStyle(c, ui.Column(c.Key("mt-face")), style.radius, style.alpha).Padding(layout.PillPadY-layout.Border, layout.PillPadX-layout.Border)
		if model.EndAsk {
			_, height := meetingOverlayFace(model)
			face.Height(float32(height)).Shrink(0) // the bubble has the rest
		}
		if model.ShowExpanded {
			face.Padding(layout.CardPadTop-layout.Border, layout.CardPadX-layout.Border, layout.CardPadY-layout.Border)
		}
		captions := model.Captions
		if captions {
			_, size := captionBandWidth(state)
			face.Padding(captionPadY-layout.Border, float32(size.padX)-layout.Border)
		}
		if model.AskingCard {
			face.Padding(0, meetingOvAskPadX-layout.Border)
		}
		if model.ShowFinishing {
			face.Justify(ui.Center)
		}
		face.DragWindow().Children(func() {
			switch {
			case model.ShowAsking:
				meetingOverlayAsking(c, state, actions)
			case model.ShowFinishing:
				meetingOverlayFinishing(c, state.FinishingText, pillLook{motion: animation.motion, phase: animation.phase})
			case captions:
				meetingCaptionBand(c, state, model, actions, local, style.font, face.Hovered())
			default:
				meetingOverlayBar(c, state, model, actions, local)
				meetingOverlayProblem(c, state.ProblemText, !model.ShowExpanded)
				if model.ShowExpanded {
					meetingOverlayExpanded(c, state, style.font, actions, local)
				}
			}
			if model.ShowExpanded {
				cardResizeEdges(c, actions.resizeMeetingCard, actions.endMeetingCardResize, &local.resizing)
			}
		})
		if model.EndAsk && local.endBelow {
			meetingEndBubble(c, actions, style, model.ShowExpanded, false)
		}
	})
	meetingAbandonDialog(c, actions, local)
}

// meetingEndBubble is End's question: a small box out of the overlay, its
// End in line with the overlay's End (above the face, or below it), in the overlay's own face,
// line and shadow, with squared corners and the question's buttons
// (meetingAskingButton): Keep recording and End. Not a dialog over the
// overlay (11-25, the user: a card in the card looked odd; then: the same
// colour and style, square corners).
func meetingEndBubble(c *ui.Context, actions meetingOverlayActions, style meetingOverlayFaceStyle, expanded, above bool) {
	k := tok(c.Theme())
	row := ui.Row(c).Height(meetingOvEndAskH).Shrink(0).Justify(ui.End).Padding(0, meetingEndBubbleRight(expanded), 0, 0)
	if above {
		row.AlignItems(ui.Start)
	} else {
		row.AlignItems(ui.End)
	}
	row.Children(func() {
		// No blur under the box (the window's is the face's): a face as
		// opaque as the overlay looks over it.
		face := k.OverlayFace.Alpha(max(style.alpha, 0.94))
		bubble := ui.Row(c.Key("mt-end-ask")).Height(meetingOvEndBubbleH).Shrink(0).Gap(8).AlignItems(ui.Center).
			Padding(0, meetingOvEndBubblePadR, 0, 12).Radius(meetingOvEndRadius).Background(face).Border(1, k.OverlayLine).
			Shadow(0, layout.ShadowY, layout.ShadowBlur, 0, ui.RGBA(0, 0, 0, layout.ShadowA)).Label(i18n.T("End this meeting?"))
		bubble.Children(func() {
			cardHead(c, i18n.T("End this meeting?")).SingleLine().Shrink(0)
			ui.Row(c).Gap(5).AlignItems(ui.Center).Shrink(0).Children(func() {
				if meetingAskingButton(c.Key("mt-end-no"), i18n.T("Keep recording"), meetingOvEndBtnH, false) {
					actions.keepMeetingRecording()
				}
				if meetingAskingButton(c.Key("mt-end-yes"), i18n.T("End"), meetingOvEndBtnH, true) {
					actions.meetingFinish()
				}
			})
		})
	})
}

var (
	mtRecDot = ui.RGB(255, 69, 58)
	mtWarn   = ui.RGB(255, 196, 92)
)

func meetingOverlayBar(c *ui.Context, state meetingOverlayViewState, model meetingOverlayModel, actions meetingOverlayActions, local *meetingOverlayLocalUI) {
	rowHeight, gap := float32(layout.RowH), float32(layout.Gap)
	if model.ShowExpanded {
		rowHeight, gap = layout.CardHeadH, layout.CardHeadGap
	}
	ui.Row(c).Height(rowHeight).Shrink(0).Gap(gap).AlignItems(ui.Center).Children(func() {
		color := ovIcon(c)
		if state.Paused {
			color = ovText2(c)
		}
		ui.Box(c).Size(layout.IconSlot, rowHeight).Shrink(0).Center().Children(func() {
			ovBadge(c, layout.IconSlot, rowHeight, ovBadgeD)
			ui.Icon(c, meetingIcon.Linear).Size(layout.IconSize, layout.IconSize).TextColor(color).Shrink(0).Label(state.StatusText)
		})
		if model.ShowExpanded && state.Live {
			meetingModeCapsule(c, state, actions, local)
			if state.TargetTitle != "" && state.Live {
				meetingTargetCapsule(c, state, actions, local)
			}
		} else {
			// Align the text's visible strokes with the waveform and SVG centers.
			title := cardHead(c, state.ModeTitle).FixedLineHeight(layout.LineH).SingleLine().Shrink(0).Translate(0, -1.5)
			if model.Captions { // the band is narrower: the title gives way, the buttons stay
				title.Shrink(1).MinWidth(0).Ellipsis("…").Tooltip(state.ModeTitle)
			}
		}
		if state.Paused {
			cardNote(c, i18n.T("Paused")).FixedLineHeight(layout.LineH).SingleLine().Shrink(0).Translate(0, -1.5)
		} else {
			// note (luojiaxuan): The light face rules the expanded bar into its parts.
			ruled := model.ShowExpanded && ovLight(c)
			ui.Row(c).Gap(8).AlignItems(ui.Center).Shrink(0).Children(func() {
				if state.ShowMicrophone {
					meetingWave(c.Key("mt-wave-mic"), icons.VoxtMicrophone, i18n.T("Microphone"), state.MicrophoneLevels)
				}
				if ruled && state.ShowMicrophone && state.ShowSystem {
					meetingBarRule(c)
				}
				if state.ShowSystem {
					meetingWave(c.Key("mt-wave-system"), icons.VolumeLoud, i18n.T("System audio"), state.SystemLevels)
				}
			})
			if ruled {
				meetingBarRule(c)
			}
		}
		timeColor := ovText2(c)
		if ovLight(c) && !state.Paused {
			timeColor = ovText(c)
		}
		ui.Box(c).Grow(1).MinWidth(meetingTimeW).Height(rowHeight).Center().Children(func() {
			ui.Text(c, state.ElapsedText).FontSize(12).FontFeatures("tnum").FixedLineHeight(layout.LineH).TextColor(timeColor).SingleLine().Shrink(0).Translate(0, -0.75)
		})
		ui.Row(c.Key("mt-actions")).Gap(meetingOvActionGap).AlignItems(ui.Center).Shrink(0).Children(func() {
			if state.Live {
				label, icon := i18n.T("Pause meeting"), icons.Pause
				if state.Paused {
					label, icon = i18n.T("Resume meeting"), icons.Play
				}
				if cardIconButton(c.Key("mt-pause"), label, label, icon, true) {
					local.menu = meetingMenuNone
					actions.meetingPauseResume()
				}
			}
			if state.Live || state.Starting { // a start that hangs can be ended
				if cardIconButton(c.Key("mt-end"), i18n.T("End meeting"), i18n.T("End meeting"), icons.Stop, true) {
					local.menu = meetingMenuNone
					if state.Starting {
						actions.meetingFinish() // a start that hangs: nothing recorded to keep
					} else {
						actions.requestMeetingFinish()
					}
				}
			}
			if model.ShowExpanded && state.Live && cardIconButton(c.Key("mt-more"), i18n.T("More"), i18n.T("More"), icons.MenuDots, true) {
				actions.toggleMeetingMenu(meetingMenuMore)
			}
			label, icon := i18n.T("Collapse"), icons.Minimize
			if model.Layout.Collapsed {
				label, icon = i18n.T("Expand"), icons.Maximize
			}
			if cardIconButton(c.Key("mt-ov-collapse"), label, label, icon, true) {
				actions.setMeetingOverlayCollapsed(!model.Layout.Collapsed)
			}
		})
	})
}

// note (luojiaxuan): meetingBarRule is a hairline between the light face's bar's parts.
func meetingBarRule(c *ui.Context) {
	ui.Box(c).Size(1, layout.CardIcon).Shrink(0).Background(ovCardRule(c))
}

func meetingModeCapsule(c *ui.Context, state meetingOverlayViewState, actions meetingOverlayActions, local *meetingOverlayLocalUI) {
	open := local.menu == meetingMenuMode
	button := ui.ButtonBase(c.Key("mt-mode")).Label(i18n.T("Meeting mode")).Checked(open).Tooltip(state.ModeHint)
	if cardMenuCapsule(c, button, state.ModeTitle, open, open, true, 1).Shrink(1).MinWidth(2 * layout.CardBtn).Clicked() {
		actions.toggleMeetingMenu(meetingMenuMode)
	}
}

// meetingCaptionBand is captions as on a screen: the newest pair, centred,
// and nothing else. The bar (source, language, pause, end) covers its top
// while the pointer is over it, and a menu opens below the bar.
func meetingCaptionBand(c *ui.Context, state meetingOverlayViewState, model meetingOverlayModel, actions meetingOverlayActions, local *meetingOverlayLocalUI, font string, hovered bool) {
	if local.menu != meetingMenuNone && local.menu != meetingMenuEnd {
		meetingOverlayBar(c, state, model, actions, local)
		meetingOverlayMenu(c, state, actions, local)
		return
	}
	if hovered != local.captionHover { // the band grows by the bar (captionHoverH)
		local.captionHover = hovered
		actions.hoverMeetingCaptions()
	}
	if state.CaptionHover { // above the captions: the audience still reads them
		meetingOverlayBar(c, state, model, actions, local)
	}
	_, size := captionBandWidth(state)
	ui.Column(c.Key("mt-captions")).Grow(1).MinHeight(0).Justify(ui.Center).AlignItems(ui.Center).Gap(captionLineGap).Children(func() {
		if len(state.Rows) == 0 {
			if !state.Paused { // paused, it is not listening; Paused says so
				ui.Text(c, i18n.T("Listening…")).FontSize(layout.CardTextSize).TextColor(ovText2(c))
			}
			return
		}
		row := state.Rows[len(state.Rows)-1]
		readingFont(ui.Text(c, row.Text).FontSize(size.source).FontWeight(readingWeight(font, 600)).TextColor(ovText(c)).TextAlign(ui.Center), font)
		if row.Translation != "" && row.Translation != row.Text {
			readingFont(ui.Text(c, row.Translation).FontSize(size.translation).TextColor(ovText(c)).TextAlign(ui.Center), font)
		}
	})
	if state.CaptionHover {
		meetingOverlayProblem(c, state.ProblemText, true)
		return
	}
	if state.ProblemText != "" && !state.Collapsed { // collapsed, the text fills the corner
		// A warning stays in sight as a mark in the corner; the bar spells it out.
		ui.Icon(c, icons.DangerTriangle.Linear).Size(14, 14).TextColor(mtWarn).Absolute().Left(captionMarkInset).Top(captionMarkInset).Tooltip(state.ProblemText)
	}
	if state.Paused { // the last caption stays up; say it is not live
		cardNote(c, i18n.T("Paused")).SingleLine().Absolute().Right(captionMarkInset).Top(captionMarkInset)
	}
}

func meetingTargetCapsule(c *ui.Context, state meetingOverlayViewState, actions meetingOverlayActions, local *meetingOverlayLocalUI) {
	open := local.menu == meetingMenuTarget
	button := ui.ButtonBase(c.Key("mt-target")).Label(i18n.T("Translate into")).Checked(open)
	// The language gives way first in a narrow bar (its name ellipsized), the buttons stay.
	if cardMenuCapsule(c, button, state.TargetTitle, open, open, true, 1).Shrink(1).MinWidth(2 * layout.CardBtn).Clicked() {
		actions.toggleMeetingMenu(meetingMenuTarget)
	}
}

func meetingWave(c *ui.Context, icon icons.Icon, label string, levels []float64) {
	const scaleX, scaleY = 0.6, 0.7
	bars := layout.WaveBars(levels)
	light := ovLight(c)
	iconColor := ovText2(c)
	if light {
		// note (luojiaxuan): The light face draws each source's icon in its waveform's colour.
		iconColor = tok(c.Theme()).OverlayMark
	}
	ui.Row(c).Gap(4).AlignItems(ui.Center).Shrink(0).Label(label).Children(func() {
		ui.Icon(c, icon.Linear).Size(12, 12).TextColor(iconColor).Shrink(0)
		ui.Row(c).Height(layout.WaveBarMaxH * scaleY).Gap(layout.WaveBarGap * scaleX).AlignItems(ui.Center).Shrink(0).Children(func() {
			for index, value := range bars {
				height := (layout.WaveBarMinH + (layout.WaveBarMaxH-layout.WaveBarMinH)*float32(value)) * scaleY
				edge := float32(1)
				if light {
					edge = waveEdge(index, len(bars))
				}
				ui.Box(c).Width(layout.WaveBarW*scaleX).Height(height).Radius(layout.WaveBarR).Gradient(tok(c.Theme()).OverlayMark.Alpha(0.98*edge), tok(c.Theme()).OverlayMark.Alpha(0.8*edge), 180).Shrink(0)
			}
		})
	})
}

func meetingOverlayProblem(c *ui.Context, message string, short bool) {
	if message == "" {
		return
	}
	ui.Row(c.Key("mt-problem")).Gap(6).AlignItems(ui.Start).Shrink(0).Margin(layout.LiveGap, 0, 0, 0).Children(func() {
		ui.Icon(c, icons.DangerTriangle.Linear).Size(14, 14).TextColor(mtWarn).Shrink(0)
		text := ui.Text(c, message).FontSize(12).TextColor(mtWarn).Grow(1).Shrink(1).MinWidth(0)
		if short {
			text.MaxLines(2).Ellipsis("…").Tooltip(message)
		}
	})
}

func meetingOverlayExpanded(c *ui.Context, state meetingOverlayViewState, font string, actions meetingOverlayActions, local *meetingOverlayLocalUI) {
	ui.Box(c).Height(1).Shrink(0).Margin(layout.CardRuleTop, 0, 0, 0).Background(ovCardRule(c))
	if local.menu != meetingMenuNone && state.Live {
		meetingOverlayMenu(c, state, actions, local)
	} else {
		meetingOverlayTranscript(c, state.Rows, font, local)
	}
}

func meetingOverlayTranscript(c *ui.Context, rows []meetingOverlayTranscriptRow, font string, local *meetingOverlayLocalUI) {
	count := max(len(rows), 1)
	local.list.FollowEnd = true
	ui.List(c.Key("mt-live"), &local.list, count).Grow(1).MinHeight(0).Margin(layout.CardRuleGap, 0, 0, 0).Gap(meetingOvRowGap).Padding(0, layout.CardInset, 0, 0).
		ItemKey(func(index int) any {
			if index < len(rows) {
				return rows[index].Key
			}
			return nil
		}).Rows(func(row ui.ListRow) {
		if row.Index >= len(rows) {
			ui.Text(c, i18n.T("Listening…")).FontSize(layout.CardTextSize).TextColor(ovText2(c))
			return
		}
		meetingOverlayLine(c, rows[row.Index], row.Index > 0, font)
	})
}

// note (luojiaxuan): meetingOverlayLine is one caption: the speaker's name in a column of its
// own on a turn's first line, a rule down the turn, and the text beside it.
func meetingOverlayLine(c *ui.Context, row meetingOverlayTranscriptRow, after bool, font string) {
	ui.Row(c).Gap(meetingOvWhoGap).AlignItems(ui.Stretch).Shrink(0).Children(func() {
		who := ui.Box(c).Width(meetingOvWhoW).Shrink(0)
		if row.First {
			whoColor := speakerColor(row.SpeakerID, !ovLight(c))
			who.Children(func() {
				ui.Text(c, row.Who).FontSize(meetingOvWhoSize).FontWeight(600).TextColor(whoColor).
					Margin(meetingOvWhoTop, 0, 0, 0).SingleLine().Ellipsis("…").Tooltip(row.Who)
			})
		}
		ui.Box(c).Width(meetingOvRuleW).Radius(meetingOvRuleW / 2).Background(ovCardRule(c)).Shrink(0).Children(func() {
			if !row.First && after {
				// note (luojiaxuan): A turn's lines share one rule across the gap between them.
				ui.Box(c).Absolute().Left(0).Right(0).Top(-meetingOvRowGap).Height(meetingOvRowGap).Background(ovCardRule(c))
			}
		})
		ui.Column(c).Gap(2).Grow(1).Shrink(1).MinWidth(0).Children(func() {
			color := ovText(c)
			if row.Live {
				color = ovLiveColor(c)
			} else if row.Translation != "" {
				color = ovText2(c)
			}
			readingFont(ui.Text(c, row.Text).FontSize(layout.CardTextSize).FontWeight(readingWeight(font, layout.CardTextWeight)).TextColor(color), font)
			if row.Translation != "" {
				readingFont(ui.Text(c, row.Translation).FontSize(meetingOvTranslationSize).TextColor(ovText(c)), font)
			}
		})
	})
}

func meetingOverlayMenu(c *ui.Context, state meetingOverlayViewState, actions meetingOverlayActions, local *meetingOverlayLocalUI) {
	ui.Column(c.Key("mt-menu")).Gap(4).Shrink(0).Margin(layout.CardRuleGap, 0, 0, 0).Children(func() {
		if local.menu == meetingMenuMode {
			for _, option := range state.Modes {
				if menuRow(c.Key("mt-mode-"+option.ID), option.Title, option.Hint, option.Selected, false) {
					actions.meetingSetModeID(option.ID)
				}
			}
			return
		}
		if local.menu == meetingMenuTarget {
			label, action := i18n.T("Live translation"), "on"
			if state.TranslationOn {
				label, action = i18n.T("Turn off live translation"), "off"
			}
			if meetingTranslationSwitch(c.Key("mt-toggle-translation"), label, state.TranslationOn) {
				actions.meetingSetTargetID(action)
			}
			ui.Box(c).Height(1).Shrink(0).Background(ovCardRule(c))
			ui.Scroll(c.Key("mt-targets")).TrackScroll(&local.targetScroll).Height(meetingOvTargetRows * ovLangRowH).Shrink(0).Children(func() {
				ui.Column(c).Gap(0).Children(func() {
					for _, option := range state.Targets {
						tip := ""
						if option.Selected {
							tip = i18n.T("Turn off translation")
						}
						if menuRowWithTooltip(c.Key("mt-target-"+option.ID), option.Title, "", option.Selected, false, tip) {
							actions.meetingSetTargetID(option.ID)
						}
					}
				})
			})
			return
		}
		for _, option := range state.MoreItems {
			clicked := menuRow(c.Key("mt-"+option.ID), option.Label, "", option.Selected, option.Danger)
			if !clicked {
				continue
			}
			switch option.ID {
			case "copy":
				actions.copyLiveMeetingTranscript()
			case "dictionary":
				actions.openMeetingDictionary()
			case "cancel":
				actions.requestMeetingDiscard()
			}
		}
	})
}

// meetingOverlayAsking is the question a meeting ends with (history off,
// or hardly anything heard): keep it or discard it. With a line saying
// why it asks, it is a card: an icon, the question over the line, and the
// buttons centred beside both; without, one row in the pill.
func meetingOverlayAsking(c *ui.Context, state meetingOverlayViewState, actions meetingOverlayActions) {
	card := state.AskingHint != ""
	// One row either way (each ui.Row is an element): the card's fills the
	// face and centres its parts, the pill's is the pill's row.
	row, button := ui.Row(c).AlignItems(ui.Center), float32(layout.CardBtn+2)
	if card {
		row, button = row.Grow(1).Gap(10), meetingOvAskBtnH
	} else {
		row = row.Height(layout.RowH).Shrink(0).Gap(8)
	}
	row.Children(func() {
		if card {
			ui.Box(c).Size(meetingOvAskBadge, meetingOvAskBadge).Radius(meetingOvAskBadge / 2).Background(mtWarn.Alpha(0.16)).Center().Shrink(0).Children(func() {
				ui.Icon(c, icons.DangerTriangle.Bold).Size(15, 15).TextColor(mtWarn).Shrink(0)
			})
		}
		ui.Column(c).Grow(1).MinWidth(0).Gap(2).Children(func() {
			ui.Text(c, state.AskingText).FontSize(layout.NoticeSize).FontWeight(600).FixedLineHeight(18).TextColor(ovText(c)).SingleLine().Ellipsis("…")
			if card {
				cardHint(c.Key("mt-ask-hint"), state.AskingHint).FixedLineHeight(15).SingleLine().Ellipsis("…")
			}
		})
		ui.Row(c).Gap(6).AlignItems(ui.Center).Shrink(0).Children(func() {
			if meetingAskingButton(c.Key("mt-discard"), state.DiscardLabel, button, false) {
				actions.meetingDiscard()
			}
			if meetingAskingButton(c.Key("mt-save"), state.KeepLabel, button, true) {
				actions.meetingSave()
			}
		})
	})
}

// meetingAskingButton is a button of the question, height high: the
// answer that loses nothing (primary) is light, the other one quiet. Under
// 28 high (End's bubble) its padding is smaller.
func meetingAskingButton(c *ui.Context, label string, height float32, primary bool) bool {
	padX := float32(14)
	if height < 28 {
		padX = 10
	}
	button := ui.ButtonBase(c).Height(height).MinWidth(2*height).Padding(0, padX-layout.Border).Radius(min(height/2, 9)).Center().Shrink(0).Label(label)
	fill, line, ink := ovInk(c, 0.1), ovInk(c, 0.12), ovText(c)
	if primary {
		fill, line, ink = meetingAskButtonFill(c, false), meetingAskButtonFill(c, false), meetingAskButtonInk(c)
	}
	if button.Hovered() {
		fill, line = ovInk(c, 0.18), ovInk(c, 0.2)
		if primary {
			fill, line = meetingAskButtonFill(c, true), meetingAskButtonFill(c, true)
		}
	}
	button.Background(fill).Border(layout.Border, line)
	return button.Children(func() {
		cardLabel(c, label, ink).SingleLine()
	}).Clicked()
}

func meetingOverlayFinishing(c *ui.Context, message string, look pillLook) {
	ui.Row(c).Height(layout.RowH).Shrink(0).Gap(8).AlignItems(ui.Center).Justify(ui.Center).Children(func() {
		overlayLoader(c, message, look, layout.LoaderDotsW)
		ui.Text(c, message).FontSize(layout.NoticeSize).TextColor(ovText(c)).SingleLine().Ellipsis("…").MinWidth(0).Shrink(1)
	})
}

func meetingAbandonDialog(c *ui.Context, actions meetingOverlayActions, local *meetingOverlayLocalUI) {
	t := c.Theme()
	ui.Modal(c.Key("mt-abandon-ask"), &local.abandon, func() {
		ui.Text(c, i18n.T("Cancel this meeting?")).Bold()
		ui.Text(c, i18n.T("The recording and any unsaved text are deleted. This cannot be undone.")).Width(px(t, 380))
		ui.Row(c).Gap(px(t, sp2)).Justify(ui.End).Children(func() {
			if ui.Button(c.Key("mt-abandon-no"), i18n.T("Keep recording")).AutoFocus().Clicked() {
				local.abandon = false
			}
			if recordButton(c.Key("mt-abandon-yes"), i18n.T("Cancel meeting")).Clicked() {
				local.abandon = false
				actions.meetingDiscard()
			}
		})
	})
}

func (local *meetingOverlayLocalUI) resetTargetScroll() {
	local.targetScroll = ui.ScrollState{}
}

// The whole row is one button, including the switch at the trailing edge.
func meetingTranslationSwitch(c *ui.Context, label string, on bool) bool {
	b := ui.ButtonBase(c).Height(ovLangRowH).Padding(0, 10).Radius(8).Shrink(0).Label(label).Checked(on).Cursor(ui.CursorPointer)
	fill := float32(0.045)
	switch {
	case b.Pressed():
		fill = 0.19
	case b.Hovered():
		fill = 0.105
	}
	track, left := ovInk(c, 0.25), float32(2)
	if on {
		track, left = tok(c.Theme()).Accent, 16
	}
	return b.Background(ovInk(c, fill)).Children(func() {
		ui.Row(c).Fill().AlignItems(ui.Center).Gap(8).Children(func() {
			cardRow(c, label).Grow(1).MinWidth(0).SingleLine().Ellipsis("…").FontWeight(600)
			ui.Box(c).Size(32, 18).Shrink(0).Radius(9).Background(track).PassThrough().Children(func() {
				ui.Box(c).Absolute().Top(2).Left(left).Size(14, 14).Radius(7).Background(ui.RGB(255, 255, 255)).PassThrough()
			})
		})
	}).Clicked()
}
