package main

// The overlay's face (overlay.go): the pill's material and row, the live
// line, the group's name, the working and notice texts and the features'
// icons.

import (
	_ "embed"
	"math"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

// ovInk is the ink at opacity a (tokens.Ink).
func ovInk(c *ui.Context, a float32) ui.Color { return tok(c.Theme()).Ink(a) }

// The live text's opacity: the body's; and, for a streaming speech model's
// words before the recognised text replaces them, a step under it.
const ovLiveAlpha, ovPreviewAlpha = 0.88, 0.70

// note (luojiaxuan): ovLight is whether the face is the light one
// (overlayTheme). The light face sets its marks on a soft accent disc
// (ovBadge).
func ovLight(c *ui.Context) bool { return !c.Theme().Dark }

// note (luojiaxuan): ovBadgeD is the disc behind the pill's icon, a little narrower than
// the row: it reaches into the padding and the gap, not the row's height.
const ovBadgeD = layout.RowH - 2

// faceStyle gives e, the face, its radius and translucent fill, hairline and
// shadow. Give it children. Reduce Transparency makes the same face opaque.
func faceStyle(c *ui.Context, e ui.Element, radius, alpha float32) ui.Element {
	if c.Preferences().ReduceTransparency {
		alpha = 1
	}
	return overlaySurface(e.Fill(), tok(c.Theme()), radius, alpha).Background(faceFill(c, alpha))
}

// faceFill is the face's fill at opacity alpha. The native window's dark
// vibrancy is gray, so pure black shows black through the face instead, as
// the Settings preview does.
func faceFill(c *ui.Context, alpha float32) ui.Color {
	fill := voiceFaceFill(c.Theme(), alpha)
	if black := ui.Hex("#000000"); c.Vibrancy() && tok(c.Theme()).Bg == black {
		return fill.Over(black)
	}
	return fill
}

// Fade the top highlight into the original fill before the transcript starts.
func sessionFace(c *ui.Context, e ui.Element, radius, alpha float32, height int, state *sessionOverlayViewState) ui.Element {
	face := voiceFace(c, e, radius, alpha)
	kind := state.Pill.Kind
	if state.Card != nil && state.Mode == ovAnswer {
		kind = state.Card.Kind
	}
	if kind != "transcribe" {
		return face
	}
	if c.Preferences().ReduceTransparency || alpha >= 1 {
		return face
	}
	// Fade only the top 18 points, including on tall result cards.
	fade := min(float32(.06), 1-alpha, max(0, alpha-.5))
	end := float32(18) / float32(max(18, height))
	rim := float32(.75)
	if c.Theme().Dark {
		rim = .32
	}
	face = face.LinearGradient(ui.LinearGradient{Angle: 180, From: faceFill(c, alpha-fade), To: faceFill(c, alpha), End: end})
	return face.BorderLinearGradient(ui.LinearGradient{Angle: 165, From: ui.RGBA(255, 255, 255, rim), To: ui.RGBA(255, 255, 255, .06)})
}

// sessionCardTheme is the one appearance source shared by the transcription,
// translation, Rewrite and Vocode cards. hideScrollbar is for cards that fade
// overflowing content instead; the live recording preview keeps its scrollbar.
func sessionCardTheme(palette, tint string, dark, black, hideScrollbar bool) *ui.Theme {
	return sessionCardThemeWithBackground(palette, "", tint, dark, black, hideScrollbar)
}

func sessionCardThemeWithBackground(palette, background, tint string, dark, black, hideScrollbar bool) *ui.Theme {
	theme := overlayThemeColors(palette, background, dark, black)
	if tint != "" {
		k := tok(theme)
		strength := float32(.16)
		if theme.Dark {
			strength = .21
		}
		theme.Panel = popAt(k, 1).Mix(ui.Hex(tint), strength)
	}
	if hideScrollbar {
		theme.Scrollbar = ui.Transparent
	}
	return theme
}

// The session overlay fills its window. The task panel sizes its window to the content.
func overlaySurface(e ui.Element, k *tokens, radius, alpha float32) ui.Element {
	// The outline is around the face, as the design's; the border's room
	// stays, which every size of the overlay counts.
	return e.Radius(radius).Background(popAt(k, alpha)).Border(layout.Border, ui.Color{}).
		Shadow(0, 0, 0, hairline, k.PopLine).Shadow(0, layout.ShadowY, layout.ShadowBlur, 0, k.Shade(.5))
}

// popAt is the overlays' face at opacity alpha (layout.FaceAlpha).
func popAt(k *tokens, alpha float32) ui.Color {
	c := k.Pop
	c.A = 255
	return c.Alpha(alpha)
}

// pillLook is how the pill draws: with the time, its live text in lines
// (Overlay.LiveLines) and their scroll (nil: a preview's, following the
// end), moving, at phase seconds, its waveform gliding (wave, the bars at a
// time; nil: straight from the levels), w DIPs wide.
type pillLook struct {
	lines  bool
	left   bool // the row starts at the left, where the text does (Overlay.Align)
	font   string
	scroll *linesScroll
	motion bool
	phase  float64
	wave   func(time.Time) layout.Wave
	w      int
	// linesW and linesH are the room of the live text in lines.
	linesW, linesH float32
}

// linesRoom is that room in a face of w by h: eight lines, or the whole lines
// that the size the user dragged the bar to leaves.
func linesRoom(pill *sessionPillViewState, w, h int) (float32, float32) {
	lines := layout.LinesMax
	if pill.Frame.W > 0 {
		lines = (h-layout.LinesHeight(0))/layout.LineH + 1
	}
	return linesWrap(w), float32(lines * layout.LineH)
}

// overlayPill is the capture bar: one
// axis from the left. Its top row is the mode's icon and name, then the Tab
// hint, the selection's quote or Translate's language; at the right what it
// does once the recording ends, and × and the end key. Under it, from the
// first word, the text (look.lines: up to layout.LinesMax lines, then it
// scrolls in the bar). The first line is reserved before speech. The thin line
// lies on its bottom edge.
func overlayPill(c *ui.Context, state *sessionOverlayViewState, look pillLook, actions sessionOverlayActions) {
	pill := &state.Pill
	words := pill.LockedText
	if state.Mode == ovRecording {
		words = pill.LiveText
	}
	if state.Mode != ovRecording || pill.Title == pill.WorkingLabel {
		if look.lines && words != "" {
			pillWorkingLines(c, state, words, look, actions)
		} else {
			pillWorkingCapsule(c, state, look, actions)
		}
		return
	}
	text := pill.LiveText
	if pill.LiveHint && pill.Starting {
		text = "" // what it waits for: the starting icon says it
	}
	dim := pill.LivePreview || pill.LiveHint
	// The face's border takes layout.Border of its padding (MyGo's border box).
	padX := float32(layout.PillPadX)
	col := ui.Column(c).Fill().AlignItems(ui.Stretch).Justify(ui.Start).Gap(layout.LiveGap).Padding(layout.PillPadY-layout.Border, padX-layout.Border).Clip() // a line shows as the face grows to it
	col.Children(func() {
		k := tok(c.Theme())
		_, parts := pillRowW(c, state, actions)
		ui.Row(c).Height(layout.RowH).Shrink(0).Gap(layout.Gap).AlignItems(ui.Center).Children(func() {
			if pill.Starting {
				startingIcon(c, pill, look)
			} else {
				pillModeIcon(c, pill, actions)
			}
			pillName(c, state)
			if !pill.Starting && pill.Quote != "" {
				pillQuote(c, pill.Quote)
			}
			if parts.hint && pill.TabHint != "" {
				pillHint(c, pill.TabHint)
			}
			if pill.SceneText != "" {
				ui.Text(c, pill.SceneText).FontSize(layout.SceneSize).TextColor(k.Text2).SingleLine().Ellipsis("…").MaxWidth(layout.SceneMaxW).MinWidth(0).Shrink(1).
					Label(pillSceneLabel(pill))
			}
			ui.Box(c).Grow(1).MinWidth(0).Margin(0, 0, 0, -layout.Gap)
			if pill.LangText != "" {
				pillLanguage(c, pill, actions) // only the target
			}
			pillControls(c, true, pill.CancelTip, actions)
		})
		switch {
		case text != "" && look.lines:
			liveLines(c.Key("ov-lines"), look.scroll, state.SessionID, text, dim, look)
		case text != "":
			liveLine(c.Key("ov-live-"+state.SessionID), text, float32(max(look.w, layout.PillW))-2*padX, look.motion, dim, look.font)
		}
		pillLine(c, state, look)
	})
}

// pillUseTranscript is the pill's way out of a stuck language-model step:
// the same skipLLM action as the answer card's Use transcript button. It
// appears as soon as the recognised text is ready for polishing, not only
// after the delayed × appears.
func pillUseTranscript(c *ui.Context, pill *sessionPillViewState, actions sessionOverlayActions) {
	if !pill.CanSkip {
		return
	}
	if cardPrimary(c.Key("ov-skip"), i18n.T("Use transcript"), actions != nil) && actions != nil {
		actions.skipLLM()
	}
}

// pillWorkingCapsule is the bar while it works on what was heard: a capsule
// with the glowing word ("Cleaning up"), the state's one green, and Use
// transcript while the language model polishes. Once the work is slow
// (pillSlowAfter) × ends the row; until then only Esc cancels. No mode
// name, time, words or thin line.
func pillWorkingCapsule(c *ui.Context, state *sessionOverlayViewState, look pillLook, actions sessionOverlayActions) {
	pill := &state.Pill
	centered := pill.Kind == "transcribe" || pill.Kind == "translate"
	centerWord := centered && !look.lines
	// Where the capsule has room for × from the start, neither the word nor Use
	// transcript moves when × shows, so no click meant for the button lands on ×.
	measure := func(k ovSized) (float32, bool) { w, _ := c.MeasureText(k.wrap, k.span()); return w, true }
	wordW, _ := measure(glowText(pill.WorkingLabel))
	slow := *pill
	slow.Slow = true
	full, _ := workingCapsuleW(&slow, measure)
	keepCancel := centerWord && pill.CanSkip && full <= look.w+1
	overCancel := centerWord && !pill.CanSkip && wordW+2*(layout.WorkGap+layout.CtrlBtn+layout.WorkEndPad) <= float32(look.w)
	rightPad := float32(layout.WorkEndPad)
	if centered && !pill.Slow && !keepCancel {
		rightPad = layout.WorkPadX
	}
	row := ui.Row(c.Key("ov-working")).Fill().AlignItems(ui.Center).Gap(layout.WorkGap).
		Padding(0, rightPad-layout.Border, 0, layout.WorkPadX-layout.Border)
	switch {
	case centerWord:
		row.Justify(ui.End)
	case centered:
		row.Justify(ui.Center)
	}
	row.Children(func() {
		cancel := pill.Slow && actions != nil
		word := func() {
			glowWords(c, "ov-glow", pill.WorkingLabel, layout.WorkSize, 500, c.Now().Add(-secondsDuration(look.phase)), look.motion)
		}
		if centerWord {
			// Centre the word in the room left of the action buttons, not over
			// them. The capsule's width already includes this room; the word's
			// own full-width layer must not take the button's pointer hits.
			right := rightPad
			controls := float32(0)
			if pill.CanSkip {
				controls += pillSkipWidthAtMeasure(c)
			}
			if cancel || keepCancel {
				if pill.CanSkip {
					controls += layout.WorkGap
				}
				controls += layout.CtrlBtn
			}
			if controls > 0 {
				right += layout.WorkGap + controls
			}
			if overCancel {
				right = layout.WorkPadX
			}
			ui.Box(c).Absolute().Left(layout.WorkPadX).Right(right).PassThrough().Justify(ui.Center).AlignItems(ui.Center).Children(word)
		} else {
			word()
		}
		pillUseTranscript(c, pill, actions)
		if centerWord {
			if cancel {
				pillControls(c, false, pill.CancelTip, actions)
			} else if keepCancel {
				ui.Box(c).Width(layout.CtrlBtn).Shrink(0)
			}
			return
		}
		if !cancel {
			return
		}
		// Only once the window has grown to it: a frame before, it ran
		// out of the capsule.
		full, _ := workingCapsuleW(pill, func(k ovSized) (float32, bool) { w, _ := c.MeasureText(k.wrap, k.span()); return w, true })
		if full > look.w+1 {
			return
		}
		ui.Box(c).Grow(1).MinWidth(0)
		pillControls(c, false, pill.CancelTip, actions)
	})
}

// pillWorkingLines is the bar while it works on words the recording showed:
// the recording's face at its size, those words where they were, and the
// glowing word in its row (× once the work is slow).
func pillWorkingLines(c *ui.Context, state *sessionOverlayViewState, words string, look pillLook, actions sessionOverlayActions) {
	pill := &state.Pill
	ui.Column(c).Fill().AlignItems(ui.Stretch).Justify(ui.Start).Gap(layout.LiveGap).Padding(layout.PillPadY-layout.Border, layout.PillPadX-layout.Border).Clip().Children(func() {
		ui.Row(c.Key("ov-working")).Height(layout.RowH).Shrink(0).Gap(layout.WorkGap).AlignItems(ui.Center).Children(func() {
			cancel := pill.Slow && actions != nil
			if pill.Kind == "transcribe" || pill.Kind == "translate" {
				if cancel {
					ui.Box(c).Width(layout.CtrlBtn).Shrink(0) // balance Cancel on the right
				}
				ui.Box(c).Grow(1).MinWidth(0)
			}
			glowWords(c, "ov-glow", pill.WorkingLabel, layout.WorkSize, 500, c.Now().Add(-secondsDuration(look.phase)), look.motion)
			pillUseTranscript(c, pill, actions)
			ui.Box(c).Grow(1).MinWidth(0)
			if cancel {
				pillControls(c, false, pill.CancelTip, actions)
			}
		})
		liveLines(c.Key("ov-lines"), look.scroll, state.SessionID, words, true, look)
	})
}

// startingIcon is the feature's icon while the microphone or the speech
// model starts (Voxt's initializing icon): it breathes, and a ring pings
// out of it (layout.MicRing, layout.MicPulse); still without motion.
func startingIcon(c *ui.Context, pill *sessionPillViewState, look pillLook) {
	d, ringA := layout.MicRing(look.phase, look.motion)
	iconA, scale := layout.MicPulse(look.phase, look.motion)
	ui.Box(c.Key("ov-starting")).Size(layout.IconSlot, layout.RowH).Shrink(0).Center().Label(pill.WaitingLabel).Children(func() {
		ring := float32(d)
		ui.Box(c).Absolute().Left((layout.IconSlot-ring)/2).Top((layout.RowH-ring)/2).Size(ring, ring).Radius(ring/2).
			Border(1.2, tok(c.Theme()).Accent.Alpha(float32(ringA)))
		ui.Icon(c, voiceKindIcon(pill.Kind).Linear).Size(layout.IconSize, layout.IconSize).TextColor(tok(c.Theme()).Accent.Alpha(float32(iconA))).
			Scale(float32(scale), float32(scale)).Shrink(0)
	})
}

// linesScroll is the scroll of session id's live text in lines: following
// its newest words unless the wheel took it up.
type linesScroll struct {
	id     string
	st     ui.ScrollState
	follow bool
}

// liveLines is session id's live text wrapped at look.linesW, as a
// text box types it (Overlay.LiveLines): as high as its lines up to
// look.linesH, then it scrolls (l, nil for none kept),
// following the newest words unless the wheel took it up to read what
// came before, until it is back at the end (#3644: the lines before the
// last ten were out of reach).
func liveLines(c *ui.Context, l *linesScroll, id, text string, preview bool, look pillLook) {
	if l == nil {
		l = &linesScroll{}
	}
	if l.id != id {
		l.id, l.st, l.follow = id, ui.ScrollState{}, true
	}
	l.follow = l.st.Y >= l.st.MaxY-1 // as the last frame laid it out: the wheel moved Y since
	if l.follow {
		l.st.Y = math.MaxFloat32 // the end, wherever the new words put it
	}
	// Keep the thumb in the right padding, clear of the text and resize edge.
	const gutter = layout.LivePadX - cardEdgeBand + 2
	ui.Scroll(c).Width(look.linesW+gutter).MaxHeight(look.linesH).Shrink(0).
		Margin(0, -gutter, 0, 0).Padding(0, gutter, 0, 0).TrackScroll(&l.st).Label(text).Children(func() {
		color := ovInk(c, ovLiveAlpha)
		if preview {
			color = ovInk(c, ovPreviewAlpha)
		}
		readingFont(ui.Text(c, text).FontSize(layout.LiveSize).FontWeight(readingWeight(look.font, layout.LiveWeight)).FixedLineHeight(layout.LineH).TextColor(color).Shrink(0), look.font)
	})
}

// liveLine is the live text on one line, width DIPs wide: at the left while
// it fits (wall 181: the text is never centred), else scrolled so that its
// newest words show at the right edge, sliding left as more come (180 ms,
// Voxt's 0.2 s ease-out), the letters at the left edge fading out to say
// that more came before. The key is the session's: a new one starts where
// its text is, not sliding.
func liveLine(c *ui.Context, text string, width float32, motion, preview bool, font string) {
	measure := func(t string) float32 { w, _ := c.MeasureText(0, liveTextKey(t, font).span()); return w }
	box := ui.Row(c).Width(width).Height(layout.LineH).Shrink(0).AlignItems(ui.Center).Clip().Label(text)
	// At the left while it fits; else its end at the right edge.
	target := min(width-measure(text), 0)
	x := target
	if motion {
		x = box.AnimateTo("x", target, ui.Animation{Duration: 180 * time.Millisecond, Ease: ui.EaseOut})
	}
	alpha := float32(ovLiveAlpha)
	if preview {
		alpha = ovPreviewAlpha
	}
	weight := readingWeight(font, layout.LiveWeight)
	shown, at, spans := text, x, []ui.Span{{Text: text, Font: font, Size: layout.LiveSize, Weight: weight, Color: ovInk(c, alpha)}}
	if x < 0 {
		shown, at, spans = fadeSpans(text, -x, ovInk(c, 1), alpha, font, measure)
		at = x + at
	}
	box.Children(func() {
		ui.RichText(c, spans...).NoWrap().Shrink(0).FixedLineHeight(layout.LineH).Translate(at, 0).Label(shown)
	})
}

// fadeSpans are the part of text that shows when it is scrolled off DIPs
// to the left, measure telling how wide a part of it is: the letters past
// the edge, where the shown part starts (from the text's start), and its
// spans, at alpha: the letters in the layout.FadeW after the edge fading
// in from it, the rest at alpha.
func fadeSpans(text string, off float32, ink ui.Color, alpha float32, font string, measure func(string) float32) (string, float32, []ui.Span) {
	r := []rune(text)
	// The first letter that ends past the edge.
	lo, hi := 0, len(r)
	for lo < hi {
		mid := (lo + hi) / 2
		if measure(string(r[:mid+1])) <= off {
			lo = mid + 1
		} else {
			hi = mid
		}
	}
	// From the end: a measured text leaves out the space it ends in.
	from := measure(text) - measure(string(r[lo:]))
	var spans []ui.Span
	weight := readingWeight(font, layout.LiveWeight)
	i, start := lo, from-off
	for ; i < len(r) && start < layout.FadeW; i++ {
		end := measure(string(r[:i+1])) - off
		mid := max(0, (start+end)/2)
		a := min(mid/layout.FadeW, 1)
		spans = append(spans, ui.Span{Text: string(r[i]), Font: font, Size: layout.LiveSize, Weight: weight, Color: ink.Alpha(alpha * (0.1 + 0.9*a))})
		start = end
	}
	if i < len(r) {
		spans = append(spans, ui.Span{Text: string(r[i:]), Font: font, Size: layout.LiveSize, Weight: weight, Color: ink.Alpha(alpha)})
	}
	return string(r[lo:]), from, spans
}

// overlayNotice is a notice: the pill with an icon and one line in place
// of the waveform; with an action, a click on it runs the action.
func overlayNotice(c *ui.Context, notice *sessionNoticeViewState, radius, alpha float32, actions sessionOverlayActions) {
	if notice == nil {
		return
	}
	t := c.Theme()
	content := func() {
		// Centred, as the pill's row: a notice narrower than layout.NoticeW
		// keeps its sides even. The border takes layout.Border of the padding.
		ui.Row(c).Fill().Padding(0, layout.PillPadX-layout.Border).Gap(layout.Gap).AlignItems(ui.Center).Justify(ui.Center).Children(func() {
			k := tok(t)
			icon, color := icons.DangerCircle, tok(t).Danger
			switch notice.Tone {
			case sessionNoticeSuccess:
				icon, color = icons.CheckCircle, k.Accent
			case sessionNoticeWarning:
				icon, color = icons.DangerTriangle, k.Warning
			case sessionNoticeInfo:
				icon, color = icons.InfoCircle, k.Accent
			}
			ui.Box(c).Size(layout.IconSlot, layout.RowH).Shrink(0).Center().Children(func() {
				switch notice.Tone {
				case sessionNoticeQuiet: // the waveform, flat
					ui.Box(c).Size(layout.IconSize, 2).Radius(1).Background(k.Text3)
				case sessionNoticeMic:
					ui.Icon(c, icons.LineMicOff.Linear).Size(layout.IconSize, layout.IconSize).TextColor(k.Warning).Shrink(0)
				default:
					ui.Icon(c, icon.Bold).Size(layout.IconSize, layout.IconSize).TextColor(color).Shrink(0)
				}
			})
			ink := k.Text
			if notice.Tone == sessionNoticeQuiet {
				ink = k.Text2
			}
			ui.Text(c, notice.Text).FontSize(layout.NoticeSize).TextColor(ink).SingleLine().Ellipsis("…").Shrink(1).MinWidth(0)
			if notice.Tone == sessionNoticeMic {
				ui.Text(c, notice.ActionLabel).FontSize(layout.NoticeSize).TextColor(k.AccentInk).SingleLine().Shrink(0)
			} else if notice.ActionLabel != "" {
				ui.Icon(c, icons.AltArrowRight.Linear).Size(14, 14).TextColor(k.Text2).Shrink(0).Margin(0, 0, 0, -2)
			}
		})
	}
	if notice.ActionLabel == "" {
		voiceFace(c, ui.Column(c.Key("ov-face")), radius, alpha).DragWindow().ContextMenu(placeMenu(actions.resetVoicePlace)).Label(notice.Text).Children(content)
		return
	}
	button := voiceFace(c, ui.ButtonBase(c.Key("ov-notice")), radius, alpha).ContextMenu(placeMenu(actions.resetVoicePlace)).Label(notice.Text + " · " + notice.ActionLabel)
	if button.Hovered() {
		button.Background(tok(t).Hover.Over(popAt(tok(t), 1)))
	}
	if button.Children(content).Clicked() {
		actions.noticeAction(notice.Action)
	}
}

// pillQuote is the recording's quote of the selection it goes over: a
// chip on one line, in the face's secondary text, its end fading out
// where it does not fit (no ellipsis).
func pillQuote(c *ui.Context, quote string) {
	measure := func(t string) float32 { w, _ := c.MeasureText(0, pillQuoteText(t).span()); return w }
	full := measure(quote)
	inner := quoteChipW(full) - 2*layout.QuotePadX - layout.QuoteIconW
	k := tok(c.Theme())
	color := k.Text2
	spans := []ui.Span{{Text: quote, Size: layout.QuoteSize, Color: color}}
	if full+2*layout.QuotePadX+layout.QuoteIconW > layout.QuoteMaxW {
		spans = tailFadeSpans(quote, inner, color, measure)
	}
	ui.Row(c.Key("ov-quote")).Width(quoteChipW(full)).Height(layout.QuoteH).Shrink(1).MinWidth(min(quoteChipW(full), layout.QuoteMinW)).
		Padding(0, layout.QuotePadX).AlignItems(ui.Center).Clip().Radius(vRadiusKey).Background(k.Fill).
		Label(i18n.T("Selected: %s", quote)).Children(func() {
		ui.Icon(c, icons.TextSquare.Linear).Size(12, 12).TextColor(k.Text3).Margin(0, layout.QuoteIconW-12, 0, 0).Shrink(0)
		ui.RichText(c, spans...).NoWrap().Shrink(0)
	})
}

// tailFadeSpans are the letters of text that fit in width (measure telling
// how wide a part of it is), the ones in the last layout.FadeW fading out
// towards the edge.
func tailFadeSpans(text string, width float32, color ui.Color, measure func(string) float32) []ui.Span {
	r := []rune(text)
	var spans []ui.Span
	start := float32(0)
	for i := range r {
		end := measure(string(r[:i+1]))
		if start >= width {
			break
		}
		a := float32(1)
		if mid := (start + end) / 2; mid > width-layout.FadeW {
			a = max(0.1, (width-mid)/layout.FadeW)
		}
		spans = append(spans, ui.Span{Text: string(r[i]), Size: layout.QuoteSize, Color: color.Alpha(a)})
		start = end
	}
	return spans
}
