package main

// The overlay's face (overlay.go): the pill's material and row, the live
// line, the group's name, the working and notice texts and the features'
// icons.

import (
	_ "embed"
	"math"
	"sync"
	"time"

	"github.com/egoist/mygo/plugins/glass"
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

// note (luojiaxuan): Colours of the face, from the overlay's theme (overlayTheme); the live
// text's is Voxt's: the ink at 85 %.
func ovText(c *ui.Context) ui.Color      { return tok(c.Theme()).OverlayText }
func ovText2(c *ui.Context) ui.Color     { return tok(c.Theme()).OverlayText2 }
func ovIcon(c *ui.Context) ui.Color      { return tok(c.Theme()).OverlayIcon }
func ovLiveColor(c *ui.Context) ui.Color { return ovInk(c, ovLiveA(c)) }

// note (luojiaxuan): ovInk is the face's ink at alpha a: white on the dark face, near-black on
// the light one, for translucent text, fills and hairlines.
func ovInk(c *ui.Context, a float32) ui.Color { return tok(c.Theme()).OverlayInk.Alpha(a) }

// ovLiveAlpha is the live text's; ovPreviewAlpha a streaming speech
// model's words so far, before the recognised text replaces them: dimmer
// than the result, yet bright enough to read a long recording by (60 %
// tired the eyes).
const ovLiveAlpha, ovPreviewAlpha = 0.85, 0.75

// note (luojiaxuan): ovLiveA and ovPreviewA are ovLiveAlpha and ovPreviewAlpha on c's face:
// on the light one near-black ink at those read grey, so both are stronger.
func ovLiveA(c *ui.Context) float32 {
	if ovLight(c) {
		return 0.96
	}
	return ovLiveAlpha
}

func ovPreviewA(c *ui.Context) float32 {
	if ovLight(c) {
		return 0.86
	}
	return ovPreviewAlpha
}

// note (luojiaxuan): ovLight is whether the face is the light one (overlayTheme). The light
// face sets its marks on a soft accent disc (ovBadge), fills its primary
// buttons with the accent (cardPrimary) and leaves its icon buttons bare.
func ovLight(c *ui.Context) bool { return !c.Theme().Dark }

// note (luojiaxuan): ovBadge is the light face's disc, d wide, behind a mark centred in a
// box w by h: the first of the box's children. The dark face has none.
func ovBadge(c *ui.Context, w, h, d float32) {
	if ovLight(c) {
		ui.Box(c).Absolute().Left((w-d)/2).Top((h-d)/2).Size(d, d).Radius(d / 2).Background(tok(c.Theme()).Accent.Alpha(0.12))
	}
}

// note (luojiaxuan): ovBadgeD is the disc behind the pill's icon, a little narrower than
// the row: it reaches into the padding and the gap, not the row's height.
const ovBadgeD = layout.RowH - 2

// faceStyle gives e, the face, its radius and translucent fill, hairline and
// shadow. Give it children.
func faceStyle(c *ui.Context, e ui.Element, radius, alpha float32) ui.Element {
	return overlaySurface(e.Fill(), tok(c.Theme()), radius, alpha)
}

// The session overlay fills its window. The task panel sizes its window to the content.
func overlaySurface(e ui.Element, k *tokens, radius, alpha float32) ui.Element {
	return e.Radius(radius).Background(k.OverlayFace.Alpha(alpha)).
		Border(1, k.OverlayLine).Shadow(0, layout.ShadowY, layout.ShadowBlur, 0, ui.RGBA(0, 0, 0, layout.ShadowA))
}

// pillLook is how the pill draws: with the time, its live text in lines
// (Overlay.LiveLines) and their scroll (nil: a preview's, following the
// end), moving, at phase seconds, its waveform gliding (wave, the bars at a
// time; nil: straight from the levels), w DIPs wide.
type pillLook struct {
	time   bool
	lines  bool
	left   bool // the row starts at the left, where the text does (Overlay.Align)
	font   string
	scroll *linesScroll
	motion bool
	phase  float64
	wave   func(time.Time) layout.Wave
	w      int
}

// overlayPill draws the recording or working pill from state: the feature's
// icon, waveform or loader, optional time and scene, live line, and any skip
// or thinking capsule. Its controls go through actions.
func overlayPill(c *ui.Context, state *sessionOverlayViewState, look pillLook, actions sessionOverlayActions) {
	pill := &state.Pill
	text, hint := pill.LiveText, pill.LiveHint
	var skip, thinkClicked bool
	// The face's border takes layout.Border of its padding (MyGo's border box).
	col := ui.Column(c).Fill().AlignItems(ui.Center).Justify(ui.Center).Padding(layout.PillPadY-layout.Border, layout.PillPadX-layout.Border)
	if text != "" || look.lines {
		col.Padding(layout.LivePadY-layout.Border, layout.LivePadX-layout.Border).Gap(layout.LiveGap)
		if look.left {
			col.AlignItems(ui.Start)
		}
	}
	if look.lines {
		col.Justify(ui.Start) // the row stays put as the lines under it grow
	}
	col.Children(func() {
		// After a recording the working row is as wide as the recording's,
		// centred, so the icon stays where it was: the loader takes the
		// waveform's slot; when a capsule comes, the feature's name gives
		// way, and the loader and the capsules take its and the slot's room
		// (recordingPillRow counts the same).
		showTime := pillShowsTime(state, look)
		named, loader := pillRowNamed(c, state)
		ui.Row(c).Height(layout.RowH).Shrink(0).Gap(layout.Gap).AlignItems(ui.Center).Children(func() {
			if state.Mode == ovRecording && pill.Starting {
				startingIcon(c, pill, look)
			} else {
				ui.Box(c).Size(layout.IconSlot, layout.RowH).Shrink(0).Center().Children(func() {
					ovBadge(c, layout.IconSlot, layout.RowH, ovBadgeD)
					ui.Icon(c, overlayKindIcon(pill.Kind).Bold).Size(layout.IconSize, layout.IconSize).TextColor(ovIcon(c)).Shrink(0).Label(pill.Title)
				})
			}
			if named {
				cardHead(c, pill.Title).SingleLine().Shrink(0).
					Label(i18n.T("Recording mode: %s", pill.Title))
				if state.Mode == ovRecording && pill.Quote != "" {
					pillQuote(c, pill.Quote)
				}
			}
			if state.Mode == ovRecording {
				waveform(c, pill.Levels[:], pill.Heard, look)
			} else {
				overlayLoader(c, pill.WorkingLabel, look, loader)
			}
			if pill.CanSkip {
				skip = cardPrimary(c.Key("ov-skip"), pill.SkipLabel, pill.SkipTooltip, true)
			}
			if pill.CanThink && pill.ThinkingLabel != "" {
				thinkClicked = cardCapsule(c.Key("ov-think"), pill.ThinkingLabel, "", true)
			}
			if showTime {
				ui.Box(c).Height(layout.RowH).Shrink(0).Center().Children(func() {
					ui.Text(c, pill.ElapsedText).FontSize(12).Font("monospace").TextColor(ovText2(c)).SingleLine().Shrink(0)
				})
			}
			if pill.SceneText != "" {
				ui.Text(c, pill.SceneText).FontSize(layout.SceneSize).TextColor(ovText2(c)).SingleLine().Ellipsis("…").MaxWidth(layout.SceneMaxW).MinWidth(0).Shrink(1).
					Label(pillSceneLabel(pill))
			}
		})
		switch {
		case hint:
			// What it waits for, centred and dim, until the live text comes.
			ui.Row(c.Key("ov-wait")).Width(float32(max(look.w, layout.PillW) - 2*layout.LivePadX)).Height(layout.LineH).Shrink(0).
				AlignItems(ui.Center).Justify(ui.Center).Clip().Children(func() {
				ui.Text(c, text).FontSize(layout.LiveSize).FontWeight(layout.LiveWeight).TextColor(ovText2(c)).SingleLine().Shrink(0)
			})
		case text != "" && look.lines:
			liveLines(c.Key("ov-lines"), look.scroll, state.SessionID, text, pill.LivePreview, look.font)
		case text != "":
			liveLine(c.Key("ov-live-"+state.SessionID), text, float32(max(look.w, layout.PillW)-2*layout.LivePadX), look.motion, pill.LivePreview, look.font)
		case look.lines:
			ui.Box(c).Height(layout.LineH).Shrink(0) // the first line's room, before any text
		}
	})
	if skip {
		actions.skipLLM()
	}
	if thinkClicked {
		actions.togglePillThinkMenu()
	}
}

// pillShowsTime: the pill shows the recording's time (Overlay.ShowTime)
// while it records, and after, still at its length, while it works on what
// was heard (not for a selection, which has none).
func pillShowsTime(state *sessionOverlayViewState, look pillLook) bool {
	return look.time && (state.Mode == ovRecording || state.Pill.Heard)
}

// pillRowNamed is whether the pill's row shows the feature's name, and
// its loader's slot: the name while it records (but while it starts) and
// while it works on a recording, unless a capsule shows; then the loader
// takes what is left of the name's and the waveform slot's room
// (layout.LoaderSlotW). Without a recording, the working row is the icon,
// the loader in the waveform's slot and the capsules.
func pillRowNamed(c *ui.Context, state *sessionOverlayViewState) (bool, float32) {
	pill := &state.Pill
	if state.Mode == ovRecording {
		return !pill.Starting, layout.WaveSlotW
	}
	if !pill.Heard {
		return false, layout.WaveSlotW
	}
	width := func(key ovSized) float32 { w, _ := c.MeasureText(0, key.span()); return w }
	if capsules := pillCapsules(pill, width); capsules > 0 {
		return false, layout.LoaderSlotW(width(kindTitleText(pill.Title)), capsules)
	}
	return true, layout.WaveSlotW
}

// pillCapsules is how wide the working pill's capsules are together, the
// Gap between them, each its text (measure) and 10 either side.
func pillCapsules(pill *sessionPillViewState, measure func(ovSized) float32) float32 {
	w, n := float32(0), 0
	add := func(text string) {
		w += measure(capsuleText(text)) + 2*10
		n++
	}
	if pill.CanSkip {
		add(pill.SkipLabel)
	}
	if pill.CanThink && pill.ThinkingLabel != "" {
		add(pill.ThinkingLabel)
	}
	if n > 1 {
		w += float32(n-1) * layout.Gap
	}
	return w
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
			Border(1.2, tok(c.Theme()).OverlayMark.Alpha(float32(ringA)))
		ui.Icon(c, overlayKindIcon(pill.Kind).Bold).Size(layout.IconSize, layout.IconSize).TextColor(tok(c.Theme()).OverlayMark.Alpha(float32(iconA))).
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

// liveLines is session id's live text wrapped at layout.LinesTextW, as a
// text box types it (Overlay.LiveLines): as high as its lines up to
// layout.LinesMax of them, then it scrolls (l, nil for none kept),
// following the newest words unless the wheel took it up to read what
// came before, until it is back at the end (#3644: the lines before the
// last ten were out of reach).
func liveLines(c *ui.Context, l *linesScroll, id, text string, preview bool, font string) {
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
	ui.Scroll(c).Width(layout.LinesTextW).MaxHeight(layout.LinesMax * layout.LineH).Shrink(0).TrackScroll(&l.st).Label(text).Children(func() {
		color := ovText(c)
		if preview {
			color = ovText(c).Alpha(ovPreviewA(c))
		}
		readingFont(ui.Text(c, text).FontSize(layout.LiveSize).FontWeight(readingWeight(font, layout.LiveWeight)).TextColor(color).Shrink(0), font)
	})
}

// liveLine is the live text on one line, width DIPs wide: at the left
// while it fits (wall 181: the text is never centred), else scrolled so that its newest words show at the right
// edge, sliding left as more come (180 ms, Voxt's 0.2 s ease-out), the
// letters at the left edge fading out to say that more came before. The
// key is the session's: a new one starts where its text is, not sliding.
func liveLine(c *ui.Context, text string, width float32, motion, preview bool, font string) {
	measure := func(t string) float32 { w, _ := c.MeasureText(0, liveTextKey(t, font).span()); return w }
	box := ui.Row(c).Width(width).Height(layout.LineH).Shrink(0).AlignItems(ui.Center).Clip().Label(text)
	// At the left while it fits; else its end at the right edge.
	target := min(width-measure(text), 0)
	x := target
	if motion {
		x = box.AnimateTo("x", target, ui.Animation{Duration: 180 * time.Millisecond, Ease: ui.EaseOut})
	}
	alpha := ovLiveA(c)
	if preview {
		alpha = ovPreviewA(c)
	}
	weight := readingWeight(font, layout.LiveWeight)
	shown, at, spans := text, x, []ui.Span{{Text: text, Font: font, Size: layout.LiveSize, Weight: weight, Color: ovInk(c, alpha)}}
	if x < 0 {
		shown, at, spans = fadeSpans(text, -x, tok(c.Theme()).OverlayInk, alpha, font, measure)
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
	from := measure(string(r[:lo]))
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

// overlayKindIcon is a feature's icon in the overlay: Voxt's mode icons
// (10-15: the overlay's icons are Voxt's, the app's pages keep Solar's).
func overlayKindIcon(kind string) icons.Icon {
	switch kind {
	case "translate":
		return icons.VoxtTranslate
	case "rewrite":
		return icons.VoxtRewrite
	}
	return icons.VoxtTranscribe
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
			icon, color := icons.DangerCircle, tok(t).Danger
			switch notice.Tone {
			case sessionNoticeSuccess:
				icon, color = icons.CheckCircle, tok(t).Success
			case sessionNoticeWarning:
				icon, color = icons.DangerTriangle, tok(t).Warning
			case sessionNoticeInfo:
				icon, color = icons.InfoCircle, tok(t).Accent
			}
			ui.Box(c).Size(layout.IconSlot, layout.RowH).Shrink(0).Center().Children(func() {
				ui.Icon(c, icon.Bold).Size(layout.IconSize, layout.IconSize).TextColor(color).Shrink(0)
			})
			ui.Text(c, notice.Text).FontSize(layout.NoticeSize).TextColor(ovText(c)).SingleLine().Ellipsis("…").Shrink(1).MinWidth(0)
			if notice.ActionLabel != "" {
				ui.Icon(c, icons.AltArrowRight.Linear).Size(14, 14).TextColor(ovText2(c)).Shrink(0).Margin(0, 0, 0, -2)
			}
		})
	}
	if notice.ActionLabel == "" {
		faceStyle(c, ui.Column(c.Key("ov-face")), radius, alpha).DragWindow().Label(notice.Text).Children(content)
		return
	}
	button := faceStyle(c, ui.ButtonBase(c.Key("ov-notice")), radius, alpha).Label(notice.Text + " · " + notice.ActionLabel)
	if button.Hovered() {
		button.Background(tok(t).OverlayFace.Mix(ovInk(c, 1), 0.055).Alpha(min(alpha+0.06, 1)))
	}
	if button.Children(content).Clicked() {
		actions.noticeAction(notice.Action)
	}
}

// The preview's background: a desktop picture of our own (a soft gradient,
// blue-violet to peach), decoded once.
//
//go:embed assets/overlay-preview-background.png
var ovPreviewPNG []byte

var ovPreviewBackground = sync.OnceValue(func() *ui.Bitmap {
	b, _ := ui.DecodeBitmap(ovPreviewPNG)
	return b
})

// The preview card: as wide as the section, ovPreviewH high, its corners
// ovPreviewRadius (Voxt's); the pill at least ovPreviewInset from its
// top or bottom edge.
const (
	ovPreviewH      = 150
	ovPreviewRadius = 18
	ovPreviewInset  = 12
)

// overlayPreview is the overlay's pill as it draws, at its size, in its
// dark theme, over a desktop picture that shows through it blurred (the
// desktop does, on the Mac), after Voxt's preview: where the settings put
// it (the bottom or the top, the distance from the edge to scale with
// its half of the card), as opaque, as round, with the time when it
// shows it. A change shows at once.
func (state settingsOverlayPreviewState) overlayPreview(c *ui.Context) {
	t := c.Theme()
	pill := state.pill
	cardH := px(t, ovPreviewH)
	// The distance from the edge, from none to ovMaxMargin, across the
	// room in the pill's half of the card: at the largest the pill still
	// shows on its side (#3785).
	room := max(cardH/2-layout.PillH-px(t, ovPreviewInset), 0)
	off := px(t, ovPreviewInset) + room*float32(min(max(state.Margin, 0), ovMaxMargin)/ovMaxMargin)
	ui.Box(c.Key("ov-preview")).FillWidth().MinWidth(0).Height(cardH).Shrink(0).Radius(px(t, ovPreviewRadius)).Clip().
		Background(ui.RGB(40, 90, 170)).Label(i18n.T("Preview of the overlay")).Children(func() {
		if bg := ovPreviewBackground(); bg != nil {
			ui.Image(c, bg).Absolute().Left(0).Top(0).Right(0).Bottom(0).Fit(ui.Cover)
		}
		place := ui.Row(c).Absolute().Left(0).Right(0).Height(layout.PillH).Justify(ui.Center)
		if state.Position == "top" {
			place.Top(off)
		} else {
			place.Bottom(off)
		}
		place.Children(func() {
			c.SetTheme(overlayTheme(state.palette, state.dark))
			row, _ := recordingPillRow(&pill.Pill, false, state.ShowTime, 0, func(k ovSized) (float32, bool) {
				width, _ := c.MeasureText(k.wrap, k.span())
				return width, true
			})
			w := row + 2*layout.PillPadX
			ui.Box(c.Key("ov-preview-pill")).Size(float32(w), layout.PillH).Shrink(0).Children(func() {
				// The blur of what is under it, then the face, positioned
				// too to paint over the blur.
				ui.Box(c).Absolute().Fill().Radius(state.faceRadius).Material(glass.Blur{Radius: 8})
				face := ui.Column(c.Key("ov-preview-face")).Absolute().Left(0).Top(0).Right(0).Bottom(0)
				faceStyle(c, face, state.faceRadius, state.faceAlpha).Children(func() {
					overlayPill(c, &pill, pillLook{time: state.ShowTime, font: state.font, w: w}, nil)
				})
			})
			c.SetTheme(t)
		})
	})
}

// pillQuote is the recording's quote of the selection it goes over: a
// chip on one line, in the face's secondary text, its end fading out
// where it does not fit (no ellipsis).
func pillQuote(c *ui.Context, quote string) {
	measure := func(t string) float32 { w, _ := c.MeasureText(0, pillQuoteText(t).span()); return w }
	full := measure(quote)
	inner := quoteChipW(full) - 2*layout.QuotePadX
	color := ovText2(c)
	spans := []ui.Span{{Text: quote, Size: layout.QuoteSize, Color: color}}
	if full+2*layout.QuotePadX > layout.QuoteMaxW {
		spans = tailFadeSpans(quote, inner, color, measure)
	}
	ui.Row(c.Key("ov-quote")).Width(quoteChipW(full)).Height(layout.QuoteH).Shrink(1).MinWidth(0).
		Padding(0, layout.QuotePadX).AlignItems(ui.Center).Clip().Radius(6).Background(ovInk(c, 0.06)).
		Label(i18n.T("Selected: %s", quote)).Children(func() {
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
