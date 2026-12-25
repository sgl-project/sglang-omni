package main

// The meeting card's first row: the dot and the time, which pause and
// resume, and at the right what else there is to press, seen under the
// pointer.

import (
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

// The time's button: its dot's place, which holds the pause sign too.
const (
	meetingStatPadX = 6
	meetingStatDotW = 12
	meetingStatGap  = 6
)

// meetingCardRow is the card's one row. Only the dot shows by itself; the
// rest comes under the pointer, its place kept. A pill has the time and its
// picture too, and grows by its controls.
func meetingCardRow(c *ui.Context, state meetingOverlayViewState, actions meetingOverlayActions, local *meetingOverlayLocalUI, animation meetingOverlayAnimation, over bool) {
	k := tok(c.Theme())
	pill, memo := state.Shape == meetingShapePill, state.Shape == meetingShapeMemo
	row := ui.Row(c.Key("mt-row")).Height(meetingCardRowH-layout.Border).Shrink(0).Gap(meetingCardRowGap).
		Padding(0, 8-layout.Border, 0, meetingCardPadX-meetingStatPadX-layout.Border).AlignItems(ui.Center)
	if (pill || memo) && !over {
		row.Padding(0, 2-layout.Border, 0, meetingCardPadX-meetingStatPadX-layout.Border) // the controls' row is there, empty
	}
	hit := local.controls[:0]
	row.Children(func() {
		stat := meetingCardStat(c, state, over)
		if state.CanPause {
			hit = append(hit, stat.Bounds())
			local.keyed = local.keyed || stat.FocusVisible()
			if stat.Clicked() {
				actions.meetingPauseResume()
			}
		}
		if pill && state.Problem != nil {
			if meetingCardTextButton(c.Key("mt-problem-short"), nil, state.Problem.Short, i18n.T("%s. Show why", state.Problem.Short), k.Warning).Clicked() {
				actions.setMeetingOverlayCollapsed(false)
			}
		} else if memo && state.Problem != nil {
			cardNote(c, state.Problem.Short).TextColor(k.Warning).SingleLine().Shrink(0).Margin(0, 5).Tooltip(state.Problem.Text)
		}
		switch {
		case pill:
			ui.Icon(c, meetingModeIcon(state.Mode).Linear).Size(13, 13).TextColor(k.Ink(.55)).Shrink(0).Label(state.ModeTitle)
		case memo:
			meetingCardWave(c, state, animation)
		}
		ui.Box(c).Grow(1).MinWidth(0)
		if !state.Controls {
			return
		}
		actionRow := ui.Row(c.Key("mt-actions")).Gap(meetingCardRowGap).AlignItems(ui.Center).Shrink(0)
		if state.Translates { // the language's name gives way
			actionRow.Shrink(1).MinWidth(0)
		}
		hit = append(hit, actionRow.Bounds())
		grows := pill || memo // the controls are there, or not
		nth := 0
		comes := func(button ui.Element) ui.Element {
			nth++
			local.keyed = local.keyed || button.FocusVisible()
			return hintComes(c, button, nth-1, over, grows)
		}
		actionRow.Children(func() {
			if grows && !over {
				return
			}
			if state.Translates {
				ink := k.Ink(.7)
				if state.TargetTitle != "" {
					ink = k.AccentInk
				}
				label := i18n.T("Translate each line")
				if comes(meetingCardTextButton(c.Key("mt-target"), &icons.LineTranslate, state.TargetTitle, label, ink).Shrink(1).Tooltip(label).Checked(local.menu == meetingMenuTarget)).Clicked() {
					actions.toggleMeetingMenu(meetingMenuTarget)
				}
			}
			if comes(meetingCardIconButton(c.Key("mt-end"), icons.LineStop, i18n.T("Stop and save"), k.Danger)).Clicked() {
				actions.requestMeetingFinish()
			}
			more := meetingCardIconFace(c.Key("mt-more"), i18n.T("More")).Checked(local.menu == meetingMenuMore)
			left := copyMark - c.Now().Sub(local.copied)
			if left > 0 {
				c.After(left)
			}
			if comes(more.Children(func() {
				copyGlyph(c, more, 16, left > 0, func() { ui.Icon(c, icons.LineMore.Linear).Size(16, 16).TextColor(k.Ink(.7)) })
			})).Clicked() {
				actions.toggleMeetingMenu(meetingMenuMore)
			}
			if state.CanFold {
				label, icon := i18n.T("Fold into a pill"), icons.LineFold
				if pill {
					label, icon = i18n.T("Expand"), icons.LineUnfold
				}
				if comes(meetingCardIconButton(c.Key("mt-fold"), icon, label, k.Ink(.7))).Clicked() {
					actions.setMeetingOverlayCollapsed(!pill)
				}
			}
		})
	})
	local.controls = hit
}

// hintComes shows a control seen under the pointer: the nth of a row, a
// little after the one before, from hintRise below; they go together.
// anew: it is built only while it shows.
func hintComes(c *ui.Context, button ui.Element, nth int, shown, anew bool) ui.Element {
	in := arrive(motionQuick)
	if shown {
		in.Delay = time.Duration(nth+1) * hintStagger
	} else {
		in = ui.Animation{Duration: motionLeave, Ease: easeIn}
	}
	if anew {
		return button.Transition(ui.ElementTransition{Animation: &in, Colors: true, Enter: &ui.Motion{Y: hintRise}})
	}
	at := button.AnimateTo("hint", b2f(shown), in)
	button.Opacity(at)
	if shown && !c.Preferences().ReduceMotion {
		button.Translate(0, hintRise*(1-at))
	}
	return button
}

// meetingCardStat is the dot and the time. While it records a press pauses
// it, and the dot turns to the sign for that under the pointer; paused, the
// sign is there, and turns to the one that resumes.
func meetingCardStat(c *ui.Context, state meetingOverlayViewState, over bool) ui.Element {
	k := tok(c.Theme())
	dot, says := k.Ink(.3), i18n.T("Meeting")
	switch state.Dot {
	case meetingDotLive:
		dot, says = k.Danger, i18n.T("Recording")
	case meetingDotProblem:
		dot, says = k.Warning, state.Problem.Short
	}
	stat := ui.ButtonBase(c.Key("mt-stat")).Height(24).Padding(0, meetingStatPadX).Gap(meetingStatGap).Radius(6).Shrink(0).AlignItems(ui.Center)
	if state.CanPause {
		buttonFace(stat, ui.Color{}, k.Ink(.08), k.Ink(.12))
		label, tip := i18n.T("Recording, %s. Pause", state.ElapsedText), i18n.T("Pause")
		if state.Paused {
			label, tip = i18n.T("Paused at %s. Resume", state.ElapsedText), i18n.T("Resume")
		}
		stat.Label(label).Tooltip(tip)
	} else {
		stat.Label(says).Disabled(true)
	}
	return stat.Children(func() {
		ui.Box(c).Size(meetingStatDotW, meetingStatDotW).Shrink(0).Center().Children(func() {
			mark := func(key string, shown bool, build func()) {
				place := ui.Box(c.Key(key)).Absolute().Left(0).Right(0).Top(0).Bottom(0).Center()
				place.Opacity(place.AnimateTo("shown", b2f(shown), arrive(motionQuick))).Children(build)
			}
			sign := func(icon icons.Icon) func() {
				return func() {
					ui.Icon(c, icon.Linear).Size(meetingStatDotW, meetingStatDotW).TextColor(k.Ink(.7)).Shrink(0)
				}
			}
			acts := state.CanPause && stat.Hovered()
			mark("dot", !state.Paused && !acts, func() { ui.Box(c).Size(8, 8).Radius(4).Background(dot).Shrink(0).Label(says) })
			mark("pause", !state.Paused && acts, sign(icons.LinePause))
			mark("paused", state.Paused && !acts, func() {
				ui.Icon(c, icons.LinePause.Linear).Size(meetingStatDotW, meetingStatDotW).TextColor(k.Ink(.5)).Shrink(0)
			})
			mark("resume", state.Paused && acts, sign(icons.LinePlay))
		})
		elapsed := cardRow(c, state.ElapsedText).FontWeight(600).FontFeatures("tnum").SingleLine().Shrink(0)
		if state.Paused {
			elapsed.TextColor(k.Ink(.45))
		}
		if !state.TimeStays {
			elapsed.Opacity(elapsed.AnimateTo("shown", b2f(over), arrive(motionQuick)))
		}
	})
}
