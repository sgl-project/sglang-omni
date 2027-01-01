package main

// A result card as a sheet of paper: a long one unrolls down from its top
// edge, its lines coming one after another; while it is written it grows
// by each new line; closing rolls it back up. A short one rises as soft
// paper (softPaper).

import (
	"strings"
	"time"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

var paperEase = ui.CubicBezier(0.22, 1, 0.36, 1)

// sheetFace is a card's face between two sizes. The window has the larger
// one at once; the face goes there inside it, its left edge still and its top
// one, or the bottom one where it opens up.
type sheetFace struct {
	liveLines bool // a growing recording preview rather than an answer

	session  string // whose card it is
	pillFor  string // the session the pill last showed for: its card rises from there
	w, h     float32
	from, to [2]float32
	at       time.Time
	dur      time.Duration
	paperAt  time.Time // when the card took the pill's place; zero: it was there
	unrolls  bool      // it came long
	foldAt   time.Time // when it began to close
	up       bool      // it opens up
}

// step moves the face towards w by h, session's card, and says whether it
// is on its way. still: at once (less motion, a drag of its edges).
func (f *sheetFace) step(now time.Time, session string, w, h int, long, still bool) bool {
	to := [2]float32{float32(w), float32(h)}
	switch {
	case f.session != session:
		f.session, f.from, f.to, f.at, f.paperAt, f.unrolls = session, to, to, time.Time{}, time.Time{}, false
		if f.pillFor == session {
			f.paperAt, f.unrolls = now, long
		}
		if f.unrolls {
			f.from = [2]float32{min(to[0], layout.AnswerW), min(to[1], layout.CardChrome+layout.CardLongLine)}
			f.at, f.dur = now, layout.CardUnfold
		}
	case f.to != to:
		took := layout.CardGrow
		if to[0] > f.to[0] || f.liveLines && to[1] > f.to[1] {
			took = layout.CardUnfold
		}
		took = max(took, f.dur-now.Sub(f.at))
		f.from, f.to = [2]float32{min(f.w, to[0]), min(f.h, to[1])}, to
		f.at, f.dur = now, took
	}
	u := float32(1)
	if !still && !f.at.IsZero() {
		u = min(1, float32(now.Sub(f.at).Seconds()/f.dur.Seconds()))
	}
	if u >= 1 {
		f.at, f.dur = time.Time{}, 0
	}
	e := paperEase(u)
	if f.liveLines {
		// Ease into each new line instead of opening most of it in the first frames.
		e = vEaseSwell(u)
	}
	f.w, f.h = f.from[0]+(to[0]-f.from[0])*e, f.from[1]+(to[1]-f.from[1])*e
	return u < 1
}

// folded is how far the card has closed, 0 to 1.
func (f *sheetFace) folded(now time.Time) float32 {
	if f.foldAt.IsZero() {
		return 0
	}
	return paperEase(min(1, float32(now.Sub(f.foldAt).Seconds()/layout.CardFold.Seconds())))
}

// material is style, a w by h face's, kept under the face as it is now.
func (f *sheetFace) material(style mygo.VibrancyStyle, w, h int) mygo.VibrancyStyle {
	if f.h > 0 && (!f.at.IsZero() || !f.foldAt.IsZero()) {
		style.Right += max(0, float64(float32(w)-f.w))
		if rest := max(0, float64(float32(h)-f.h)); f.up {
			style.Top += rest
		} else {
			style.Bottom += rest
		}
	}
	return style
}

// paperFace draws e, the card's face, at the size it has now, and returns
// that size's height and whether the card is still on its way there.
func paperFace(c *ui.Context, e ui.Element, f *sheetFace, session string, w, h int, long, still, motion bool) (height int, moving bool) {
	now := c.Now()
	moving = f.step(now, session, w, h, long, still || !motion)
	since := vMorph
	if !f.paperAt.IsZero() {
		since = now.Sub(f.paperAt)
	}
	switch fold := f.folded(now); {
	case fold > 0:
		f.h = max(float32(h)*(1-fold), min(float32(h), layout.CardChrome))
		moving = true
		e.Opacity(1 - fold)
	case !motion:
		if since < layout.CardAppear {
			c.After(frameTime)
			e.Opacity(float32(since.Seconds() / layout.CardAppear.Seconds()))
		}
	case !f.unrolls:
		softPaper(c, e, since, true)
	}
	if long {
		k := tok(c.Theme())
		e.Shadow(0, layout.ShadowY, layout.ShadowBlur, 0, k.Shade(.5)).Shadow(0, layout.ShadowY+2, layout.ShadowBlur, 0, ui.RGBA(0, 0, 0, .08*f.h/float32(h)))
	}
	if !moving {
		return h, false
	}
	c.After(frameTime)
	e.Width(f.w).Height(f.h)
	return int(f.h), true
}

// cardParagraphs is a long result's text, its paragraphs layout.CardParaGap apart.
func cardParagraphs(c *ui.Context, f *sheetFace, text ovSized, highlights []textHighlight, color ui.Color, selectable, motion bool) ui.Element {
	parts, starts := paragraphs(text.text)
	column := ui.Column(c.Key("long")).Width(text.wrap).MinWidth(0).Gap(layout.CardParaGap)
	readingFont(column.FontSize(text.size).LineHeight(float32(layout.CardLongLine)/layout.CardLongSize).TextColor(color), text.font)
	if text.weight != 0 {
		column.FontWeight(text.weight)
	}
	if selectable {
		column.Selectable()
	}
	within := func(from, to int) []textHighlight {
		var out []textHighlight
		for _, h := range highlights {
			if h.Start < to && h.End > from {
				out = append(out, textHighlight{Start: max(h.Start, from) - from, End: min(h.End, to) - from})
			}
		}
		return out
	}
	since := c.Now().Sub(f.paperAt)
	coming := motion && f.unrolls && since < layout.CardLinesIn+layout.CardLineIn
	return column.Children(func() {
		if !coming {
			for index, part := range parts {
				dictionaryText(c.Key(index), part, within(starts[index], starts[index]+len(part)))
			}
			return
		}
		c.After(frameTime)
		var lines [][]string
		n := 0
		for _, part := range parts {
			wrapped := wrappedLines(part, text.size, text.weight, text.font, text.wrap)
			lines, n = append(lines, wrapped), n+len(wrapped)
		}
		stagger := min(layout.CardLineAfter, layout.CardLinesIn/time.Duration(max(n, 1)))
		line := 0
		for index, part := range parts {
			ui.Column(c.Key("coming").Key(index)).Children(func() {
				at := 0
				for _, words := range lines[index] {
					at += max(strings.Index(part[at:], words), 0)
					in := paperEase(max(0, min(1, float32((since-time.Duration(line)*stagger).Seconds()/layout.CardLineIn.Seconds()))))
					from := starts[index] + at
					dictionaryText(c.Key(line), words, within(from, from+len(words))).SingleLine().Opacity(in).Translate(0, 4*(1-in))
					at += len(words)
					line++
				}
			})
		}
	})
}

// cardFade fades the foot of e, a text that goes on under it, into the
// face; left is how much of the text is below, asked as e, r, is painted.
func cardFade(c *ui.Context, e ui.Element, alpha float32, left func(r ui.Rect) float32) ui.Element {
	face := voiceFaceFill(c.Theme(), 1)
	return e.DrawOver(func(p *ui.Painter, r ui.Rect) {
		strength := min(1, left(r)/layout.CardLongLine) * alpha
		if strength <= 0 {
			return
		}
		h := r.H * layout.CardFadeShare
		p.FillGradient(ui.Rect{X: r.X, Y: r.Y + r.H - h, W: r.W, H: h},
			ui.LinearGradient{Angle: 180, Stops: []ui.GradientStop{{Color: face.Alpha(0), At: 0}, {Color: face.Alpha(strength), At: 1}}}, 0)
	})
}

// cardSource is the line over a long translation that says what it was
// made from; a click shows it, and folds it.
func cardSource(c *ui.Context, card *sessionCardViewState, font string, scroll *ui.ScrollState, actions sessionOverlayActions) {
	if card.SourceLine == "" {
		return
	}
	k := tok(c.Theme())
	line := ui.ButtonBase(c.Key("card-source")).Height(layout.CardSourceH).Margin(0, 0, layout.CardSourceGap, 0).AlignSelf(ui.Start).Shrink(0).Label(card.SourceLine).Expanded(card.SourceOpen)
	turn := float32(0)
	if card.SourceOpen {
		turn = 90
	}
	turn = line.Animate("turn", turn, hoverFade)
	if line.Children(func() {
		ui.Row(c).Gap(4).AlignItems(ui.Center).Children(func() {
			ui.Text(c, card.SourceLine).FontSize(layout.CardNoteSize).TextColor(k.Ink(.5)).SingleLine()
			ui.Icon(c, icons.AltArrowRight.Linear).Size(10, 10).TextColor(k.Ink(.5)).Rotate(turn).Shrink(0)
		})
	}).Clicked() {
		actions.toggleSource()
	}
	if !card.SourceOpen {
		return
	}
	ui.Scroll(c.Key("card-source-text")).Height(float32(card.SourceLines * layout.CardSourceLine)).Shrink(0).TrackScroll(scroll).Children(func() {
		readingFont(ui.Text(c, card.Source).FontSize(layout.CardSourceSize).FixedLineHeight(layout.CardSourceLine).TextColor(k.Ink(.7)).
			Margin(0, layout.CardLongPadR-layout.CardLongPadX, 0, 0).Shrink(0).Selectable(), font)
	})
	ui.Box(c).Height(hairline).Margin(layout.CardSourceGap, 0).Shrink(0).Background(k.Line)
}
