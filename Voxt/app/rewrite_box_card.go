package main

// The Ask card (the input box): its quotes, the answer's place while
// nothing is written yet, and the composer's last slot (Send, the stop
// square, the answer's way out).

import (
	"math"
	"strings"
	"unicode"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

// boxQuotesShown is how many quotes show before the rest fold into
// "+N more".
const boxQuotesShown = 3

// boxQuoteWords counts text's words as "312 words": a run of
// letters or digits, each Han, kana or Hangul character one.
func boxQuoteWords(text string) int {
	n, in := 0, false
	for _, r := range text {
		switch {
		case cjk(r):
			n, in = n+1, false
		case unicode.IsLetter(r) || unicode.IsDigit(r):
			if !in {
				n++
			}
			in = true
		default:
			in = false
		}
	}
	return n
}

// boxQuoteView is a quote: a hairline at its left; alone, two
// lines of it fading at the end and under them, in grey, where it is from
// and its length ("From Slack, 7 words"), Show all when there is more; one
// of several, one line and where it is from at the right. remove (nil:
// none) is its × (a pasted text's; the selection's is in the header's ⋯).
//
// faceW is the card's width, to tell whether the text runs past its lines
// (the fade is drawn only then). appName is the app the text is from ("":
// its source's words).
func boxQuoteView(c *ui.Context, key string, segment boxTextSegment, font string, one bool, faceW float32, appName string, local *rewriteBoxLocalUI, removeLabel string, remove func()) {
	k := tok(c.Theme())
	expanded := local.expandedText[key]
	lines := 2
	if !one {
		lines = 1
	}
	more := one && (segment.Lines > lines || segment.Chars > 120)
	source := segment.Source
	if appName != "" {
		source = i18n.T("From %s", appName)
	}
	ui.Row(c.Key(key)).Shrink(0).Gap(10).AlignItems(ui.Stretch).Children(func() {
		ui.Box(c).Width(vLineWidth).Shrink(0).Background(k.PopLine)
		ui.Column(c).Grow(1).MinWidth(0).Gap(4).Children(func() {
			align := ui.Start
			if !one {
				align = ui.Center
			}
			ui.Row(c).Gap(8).AlignItems(align).Children(func() {
				// Only the lines shown: the rest is not text on the card
				// until Show all. One of several is all its lines in one.
				text := boxClipText(segment.Text, boxTextCollapseChars)
				if !one {
					text = strings.Join(strings.Fields(text), " ")
				} else if parts := strings.SplitN(text, "\n", lines+1); len(parts) > lines {
					text = strings.Join(parts[:lines], "\n")
				}
				textW := faceW - 2*layout.CardPadX - vLineWidth - 10
				if remove != nil {
					textW -= 8 + layout.CardBtn
				}
				if !one {
					sourceW, _ := c.MeasureText(0, ui.Span{Text: source, Size: 11})
					textW -= min(sourceW, 110) + 8
				}
				_, lineH := c.MeasureText(textW, ui.Span{Text: "x", Size: 12, Font: font})
				_, textH := c.MeasureText(textW, ui.Span{Text: text, Size: 12, Font: font})
				overflows := textH > lineH*float32(lines)+1 || one && segment.Lines > lines
				ui.Box(c).Grow(1).MinWidth(0).Clip().Children(func() {
					if expanded {
						ui.Scroll(c.Key("full-text")).MaxHeight(150).TrackScroll(&local.textScroll).Children(func() {
							readingFont(ui.Text(c, boxClipText(segment.Text, boxTextShownChars)).FontSize(12).TextColor(k.Text2).Selectable(), font)
						})
						return
					}
					// A space ends the cut text, not "…" (MyGo's default for
					// an empty one): the fade below ends it.
					readingFont(ui.Text(c, text).FontSize(12).TextColor(k.Text2).MaxLines(lines).Ellipsis(" "), font)
					if !overflows {
						return
					}
					// The end fades out instead of an ellipsis: a
					// short ramp of the card's raised surface over the last
					// line's end (MyGo has no text mask).
					fade := ui.LinearGradient{Angle: 90, Stops: []ui.GradientStop{{Color: k.Pop.Alpha(0), At: 0}, {Color: k.Pop, At: 1}}}
					ui.Box(c).Absolute().Right(0).Bottom(0).Width(40).Height(16).Draw(func(p *ui.Painter, r ui.Rect) { p.FillGradient(r, fade, 0) })
				})
				if !one {
					ui.Text(c, source).FontSize(11).TextColor(k.Text3).SingleLine().Shrink(0).MaxWidth(110).Ellipsis(" ")
				}
				if remove != nil && voiceIconButton(c.Key("remove-text"), removeLabel, "", icons.Close, true) {
					remove()
				}
			})
			if !one {
				return
			}
			ui.Row(c).Gap(8).AlignItems(ui.Center).Children(func() {
				ui.Text(c, i18n.T("%s, %d words", source, boxQuoteWords(segment.Text))).FontSize(11).TextColor(k.Text3).SingleLine()
				if !more {
					return
				}
				label := i18n.T("Show all")
				if expanded {
					label = i18n.T("Show less")
				}
				if boxWordButton(c, "toggle-text", label) {
					if local.expandedText == nil {
						local.expandedText = map[string]bool{}
					}
					local.expandedText[key] = !expanded
				}
			})
		})
	})
}

// boxWordButton is a quiet word button (Show all, +N more): text.secondary,
// text.primary under the pointer; never green (the state's one green is
// its main control).
func boxWordButton(c *ui.Context, key, label string) bool {
	k := tok(c.Theme())
	button := ui.ButtonBase(c.Key(key)).Height(18).Label(label)
	color := k.Text70
	if button.Hovered() {
		color = k.Ink(1)
	}
	return button.Children(func() {
		ui.Text(c, label).FontSize(11).FontWeight(500).TextColor(color).SingleLine()
	}).Clicked()
}

// boxQuotesMore is the "+N more" row of folded quotes, opening them.
func boxQuotesMore(c *ui.Context, n int, local *rewriteBoxLocalUI) {
	ui.Row(c).Justify(ui.End).Children(func() {
		if boxWordButton(c, "quotes-more", i18n.T("+%d more", n)) {
			if local.expandedText == nil {
				local.expandedText = map[string]bool{}
			}
			local.expandedText["quotes"] = true
		}
	})
}

// boxQuoteCount is how many quotes the composer holds: the selection and
// the pasted texts.
func boxQuoteCount(state rewriteBoxViewState) int {
	n := 0
	if state.Selection != "" {
		n++
	}
	for _, segment := range state.TextSegments {
		if segment.Pasted {
			n++
		}
	}
	return n
}

// boxWaiting is an answer asked for with nothing written yet: in its
// place, one line of glowing words, the words coming in where they
// were.
func boxWaiting(block sessionCardBlock) bool {
	text := strings.TrimSpace(block.Text)
	return block.Live && !block.User && (text == "" || text == "…")
}

// boxGlow is the glowing words in a waiting answer's place.
func boxGlow(c *ui.Context, motion bool, phase float64) {
	ui.Box(c.Key("box-waiting")).Height(28).Shrink(0).AlignSelf(ui.Start).AlignItems(ui.Center).Children(func() {
		glowWords(c, "box-glow", i18n.T("Writing"), 13, 500, c.Now().Add(-secondsDuration(phase)), motion)
	})
}

func boxHasInput(state rewriteBoxViewState, local *rewriteBoxLocalUI) bool {
	return strings.TrimSpace(local.text) != "" || len(state.TextSegments) > 0 || state.ManualImages > 0
}

// boxAnswered says whether the card holds an answer to take.
func boxAnswered(state rewriteBoxViewState) bool {
	return state.Card != nil && !state.Card.Failed && state.Card.CanCopy
}

// boxWriting says whether the answer is being written: the stop square.
func boxWriting(state rewriteBoxViewState) bool {
	return state.Stoppable || state.Card != nil && state.Card.CanStopAnswer
}

// The composer keeps Send in the same place after each response.
func boxLastSlot(c *ui.Context, state rewriteBoxViewState, actions rewriteBoxActions, local *rewriteBoxLocalUI) {
	switch {
	case boxWriting(state) && !state.CanInterrupt:
		boxWritingStop(c, state, actions)
	case state.Recording && !state.CanInterrupt && !boxHasInput(state, local):
		if boxStopSquare(c, i18n.T("Stop and send"), i18n.T("Stop and send"), true) {
			actions.textChanged(local.text)
			actions.send()
		}
	default:
		if cardGreen(c.Key("box-send"), i18n.T("Send"), state.CanSend || state.CanInterrupt, i18n.Keys("⌘↵"), true) {
			actions.textChanged(local.text)
			actions.send()
		}
	}
}

// boxWritingStop is the stop square while the answer is written.
func boxWritingStop(c *ui.Context, state rewriteBoxViewState, actions rewriteBoxActions) {
	if !boxStopSquare(c, i18n.T("Stop"), i18n.T("Stop"), false) {
		return
	}
	if state.Stoppable {
		actions.stop()
	} else {
		actions.card.stopLLM()
	}
}

// boxStopSquare is the stop square: the green end key while it listens;
// neutral while the answer is written (the glowing words are the green).
func boxStopSquare(c *ui.Context, label, tip string, listening bool) bool {
	k := tok(c.Theme())
	button := ui.ButtonBase(c.Key("box-stop")).Size(layout.CardBtn, layout.CardBtn).Radius(vRadiusControl).Center().Shrink(0).
		Label(label).Tooltip(tip)
	return button.Children(func() {
		if listening {
			voiceEndKey(c)
			return
		}
		ui.Box(c).Size(layout.CardBtn, layout.CardBtn).Radius(vRadiusControl).Background(k.Ink(.10)).Shrink(0).Center().Children(func() {
			ui.Box(c).Size(layout.StopD, layout.StopD).Radius(2).Background(k.Text)
		})
	}).Clicked()
}

// boxComposer is the card's foot: a field for typing and pasting, which
// stays the user's while Voxt listens; under it what is heard, which goes
// after the typed text once it is polished; under them + at the left, the
// microphone while nothing else is there to do, and the last slot at the
// right; the thin line on its bottom edge while it listens.
func boxComposer(c *ui.Context, state rewriteBoxViewState, actions rewriteBoxActions, local *rewriteBoxLocalUI) {
	k := tok(c.Theme())
	ui.Column(c.Key("box-composer")).DrawOver(func(_ *ui.Painter, r ui.Rect) {
		local.fit.composerBottom = r.Y + r.H
	}).Shrink(0).Radius(vRadiusGroup).Background(k.Field).Border(hairline, k.PopLine).Padding(0, 0, 6, 0).Children(func() {
		ui.Box(c).Shrink(0).Children(func() {
			boxTextEditor(c, -1, &local.text, state, actions, local)
		})
		boxHeard(c, state, actions, local)
		ui.Row(c.Key("box-footer")).Height(layout.CardFootH).Shrink(0).Padding(0, 4, 0, 4).Gap(4).AlignItems(ui.Center).Children(func() {
			writing := boxWriting(state)
			if !writing {
				boxAdd(c, actions, local)
			}
			if !writing && !state.Recording && !state.VoiceLive {
				label, tip, icon := i18n.T("Speak"), withKeys(i18n.T("Speak"), state.SpeakKeys), icons.VoxtRewrite
				if state.Card != nil && state.Card.CanFollowUp {
					label, tip, icon = i18n.T("Ask about this"), state.Card.FollowTooltip, icons.VoxtRewrite
				}
				if voiceIconButton(c.Key("box-mic"), label, tip, icon, state.CanSpeak) {
					actions.speak()
				}
				if state.Card != nil {
					cardSelectionChip(c, actions.cardLocal().Card)
				}
			}
			ui.Box(c).Grow(1).MinWidth(0)
			if state.CanInterrupt {
				boxWritingStop(c, state, actions)
			}
			boxLastSlot(c, state, actions, local)
		})
	})
}

// boxHeardMax is the most lines the composer's field shows, and the voice
// preview under it: past them each scrolls.
const boxHeardMax = 6

// boxHeard is the voice preview under the field: what is said, as it is
// heard, over the input level's thin line. It grows to boxHeardMax lines and
// then scrolls, with a scroll bar that always shows, the newest words in
// view unless the user scrolled up.
func boxHeard(c *ui.Context, state rewriteBoxViewState, actions rewriteBoxActions, local *rewriteBoxLocalUI) {
	if !state.VoiceLive {
		local.heardScroll = ui.ScrollState{}
		return
	}
	k := tok(c.Theme())
	ui.Column(c.Key("box-heard")).Shrink(0).Margin(0, 8, 2, 8).Children(func() {
		ui.Box(c).Height(hairline).Shrink(0).Background(k.PopLine)
		ui.Row(c).Padding(7, 0, 9, 0).Gap(8).AlignItems(ui.Start).Children(func() {
			icon := func() {
				ink := k.Text3
				if state.Recording {
					ink = k.Text2
				}
				ui.Icon(c, icons.VoxtTranscribe.Bold).Size(14, 14).TextColor(ink).Shrink(0).Margin(2, 0, 0, 0).Label(i18n.T("The spoken instruction"))
			}
			if !state.Recording {
				icon()
			} else if ui.ButtonBase(c.Key("box-mic-off")).Shrink(0).Label(i18n.T("Turn off the microphone")).Tooltip(i18n.T("Turn off the microphone")).Children(icon).Clicked() {
				actions.micOff()
			}
			words, color := state.VoiceLine, k.Text
			if words == "" {
				words, color = i18n.T("Listening"), k.Text3
			}
			if local.heardScroll.Y >= local.heardScroll.MaxY-2 {
				local.heardScroll.Y = math.MaxFloat32
			}
			_, line := c.MeasureText(0, ui.Span{Text: "Ag", Font: state.ReadingFont, Size: layout.CardTextSize})
			view := ui.Scroll(c.Key("box-heard-scroll")).Grow(1).MinWidth(0).MaxHeight(boxHeardMax*line).Padding(0, boxBarRoom, 0, 0).TrackScroll(&local.heardScroll)
			boxScrollBar(view, k, &local.heardScroll).Children(func() {
				readingFont(ui.Text(c, words).FontSize(layout.CardTextSize).TextColor(color).Selectable(), state.ReadingFont)
			})
		})
		if state.Recording {
			line := thinLine{Mode: lineListen, Epoch: c.Now().Add(-secondsDuration(state.Phase)), Motion: state.Motion, Bare: true, Quiet: true}
			if state.Heard {
				for _, v := range state.Levels[len(state.Levels)-3:] {
					line.Level = max(line.Level, v)
				}
			}
			w := float32(state.FaceWidth) - 2*layout.CardPadX - 2*vInsetLine - 16
			drawThinLine(c, "box-voice-line", w, line).Label(i18n.T("Input level")).Absolute().Left(vInsetLine).Bottom(0)
		}
	})
}

// boxBarRoom is the room a scroll bar takes beside the text.
const boxBarRoom = 14

// boxScrollBar draws the vertical scroll bar of e, scrolled by s, as the
// toolkit draws Voxt's others: the same colour, width and place, where it is
// dragged and clicked. The toolkit shows them under the pointer only, and in
// this card not at all, while this one shows whenever there is more to read.
func boxScrollBar(e ui.Element, k *tokens, s *ui.ScrollState) ui.Element {
	return e.DrawOver(func(p *ui.Painter, r ui.Rect) {
		if s.MaxY <= .5 {
			return
		}
		const width, edge = 6, 3
		track := r.H - 4
		thumb := min(max(track*r.H/(r.H+s.MaxY), 24), track)
		y := r.Y + 2 + (track-thumb)*min(max(s.Y/s.MaxY, 0), 1)
		p.Fill(ui.Rect{X: r.X + r.W - width - edge, Y: y, W: width, H: thumb}, k.scrollbar(), width/2)
	})
}

// boxAdd is the composer's +: a menu to add pictures, a file or the
// clipboard.
func boxAdd(c *ui.Context, actions rewriteBoxActions, local *rewriteBoxLocalUI) {
	add := boxMenuButton(c, "box-add", i18n.T("Add"), icons.Add)
	if add.Clicked() {
		local.addOpen = !local.addOpen
	}
	ui.Popover(c, add, &local.addOpen, func() {
		ui.Column(c).MinWidth(180).Children(func() {
			if menuRow(c.Key("box-choose-images"), i18n.T("Choose images"), "", false, false) {
				local.addOpen = false
				actions.chooseImages()
			}
			if menuRow(c.Key("box-choose-file"), i18n.T("Choose file"), "", false, false) {
				local.addOpen = false
				actions.chooseFile()
			}
			if menuRow(c.Key("box-paste-clipboard"), i18n.T("Paste clipboard"), "", false, false) {
				local.addOpen = false
				services := c.Services()
				if !actions.paste(services) {
					index, start, end := boxClipboardEditor(actions.viewState(), local)
					actions.pasteClipboard(services, index, start, end)
					local.text = actions.viewState().Text
				}
			}
		})
	})
}

// boxMore is the header's ⋯: the panel's place. Switching the mode is the
// icon's.
func boxMore(c *ui.Context, state rewriteBoxViewState, actions rewriteBoxActions, local *rewriteBoxLocalUI) {
	more := boxMenuButton(c, "box-more", i18n.T("More"), icons.MenuDots)
	if more.Clicked() {
		local.moreOpen = !local.moreOpen
	}
	ui.Popover(c, more, &local.moreOpen, func() {
		ui.Column(c).MinWidth(180).Children(func() {
			if canClearSessions(state.Sessions) && menuRow(c.Key("clear-sessions"), i18n.T("Clear all sessions…"), "", false, true) {
				local.moreOpen = false
				actions.card.askClearSessions()
			}
			if menuRow(c.Key("box-reset-place"), i18n.T("Reset position"), "", false, false) {
				local.moreOpen = false
				actions.resetPlace()
			}
		})
	})
}

// boxModeIcon is the header's one icon, Rewrite's: while the
// card's recording can still switch it is the mode chip, Tab.
func boxModeIcon(c *ui.Context, canSwitch bool, switchMode func()) {
	if !canSwitch {
		voiceModeTile(c, icons.VoxtRewrite, i18n.T("Rewrite"))
		return
	}
	button := ui.ButtonBase(c.Key("box-mode")).Radius(vRadiusControl).Shrink(0).Label(i18n.T("Switch mode"))
	if tooltip(c, button, withKeys(i18n.T("Switch mode"), "Tab")).Children(func() {
		voiceModeTile(c, icons.VoxtRewrite, i18n.T("Rewrite"))
	}).Clicked() {
		switchMode()
	}
}

// boxMenuButton is an icon button that opens a menu.
func boxMenuButton(c *ui.Context, key, label string, icon icons.Icon) ui.Element {
	k := tok(c.Theme())
	button := ui.ButtonBase(c.Key(key)).Size(layout.CardBtn, layout.CardBtn).Radius(vRadiusControl).Center().Shrink(0).Label(label).Tooltip(label)
	if button.Hovered() {
		button.Background(k.Fill)
	}
	return button.Children(func() {
		ui.Icon(c, icon.Linear).Size(layout.CardBtnIcon, layout.CardBtnIcon).TextColor(k.Text70)
	})
}

// boxFitMeasure is how the card's face grows to its content (no
// empty room): each paint, how high each scroll is drawn and how high
// what it holds is, and how far fixed rows push the composer past the
// face's foot. The face's height plus what they hold beyond what they
// show and past that foot is the height the content asks for.
type boxFitMeasure struct {
	turns, inputs  struct{ shown, held float32 }
	composerBottom float32
	posted         float32 // the last height asked for
}

// begin starts a paint's measure: a scroll not drawn holds nothing.
func (m *boxFitMeasure) begin() {
	m.turns.shown, m.turns.held, m.inputs.shown, m.inputs.held = 0, 0, 0, 0
	m.composerBottom = 0
}

// end takes the face's drawn rectangle and asks for the height its content
// wants when that changed.
func (m *boxFitMeasure) end(face ui.Rect, fit func(float32)) {
	contentBottom := face.Y + face.H - (layout.CardPadY - layout.Border)
	overflow := max(float32(0), m.composerBottom-contentBottom)
	want := face.H + overflow + (m.turns.held - m.turns.shown) + (m.inputs.held - m.inputs.shown)
	if fit == nil || want <= 0 || abs32(want-m.posted) < 1 {
		return
	}
	m.posted = want
	fit(want)
}
