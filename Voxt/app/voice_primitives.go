package main

// The voice surfaces' four building blocks: the thin line, the glowing
// words, the soft paper and the words coming in. Each draws from the tokens
// (ui_tokens.go) and takes motion: false (the desktop asks for less motion)
// draws it still.

import (
	"math"
	"strings"
	"time"
	"unicode"

	"github.com/egoist/mygo/ui"
)

// frameTime is how soon a moving block asks for its next frame.
const frameTime = 16 * time.Millisecond

// lineMode is what a thin line says.
type lineMode int

const (
	lineListen lineMode = iota // centred, its length with the voice
	lineThink                  // a light sliding across: something is being worked on
	lineFill                   // from the left to a progress
	lineDone                   // filling, then closing to the middle, then gone
)

// thinLine is how a thin line draws: Level (listen) and Progress (fill)
// from 0 to 1; Epoch is when its mode began, which think's slide and
// done's close run from.
type thinLine struct {
	Mode     lineMode
	Level    float64
	Progress float64
	Epoch    time.Time
	Motion   bool
	// Bare draws no track: only the bright part, as a surface's bottom edge
	// does. Quiet draws it in text.secondary, not green: where something
	// else is the state's one green (the stop square while it listens).
	Bare, Quiet bool
}

// lineSpan is where the line's bright part is at elapsed seconds into its
// mode, as fractions of its width (start, length), and how strong.
func (l thinLine) lineSpan(elapsed float64) (start, length, alpha float64) {
	switch l.Mode {
	case lineThink:
		if !l.Motion {
			return 0.36, 0.28, 1 // still in the middle
		}
		u := math.Mod(elapsed/vSweep.Seconds(), 1)
		length = 0.16 + 0.24*math.Sin(math.Pi*u) // 16 % → 40 % → 16 %
		at := float64(vEaseSwell(float32(u)))
		return -length + (1+length)*at, length, 1
	case lineFill:
		p := min(max(l.Progress, 0), 1)
		return 0, p, 1
	case lineDone:
		d := elapsed / vBeat.Seconds()
		if !l.Motion || d >= 1 {
			return 0, 0, 0
		}
		if d < 0.5 {
			length = float64(vEaseStandard(float32(d * 2)))
			return (1 - length) / 2, length, 1
		}
		length = 1 - float64(vEaseStandard(float32((d-0.5)*2)))
		return (1 - length) / 2, length, length
	}
	level := min(max(l.Level, 0), 1)
	length = 0.22 + 0.56*level // 22 %–78 % with the voice
	if level < 0.04 {
		length = 0.14 // quiet: short, breathing a little
		if l.Motion {
			length += 0.02 * math.Sin(2*math.Pi*elapsed/vBeat.Seconds())
		}
	}
	return (1 - length) / 2, length, 1
}

// moves is whether the line changes with time, and asks for frames.
func (l thinLine) moves() bool {
	switch l.Mode {
	case lineThink:
		return l.Motion
	case lineDone:
		return l.Motion
	case lineListen:
		return l.Motion && l.Level < 0.04
	}
	return false
}

// drawThinLine draws a thin line w wide: a faint track, and over it the
// bright part fading out at both ends, 1 DIP high on whole pixels.
func drawThinLine(c *ui.Context, key any, w float32, l thinLine) ui.Element {
	k := tok(c.Theme())
	return ui.Box(c.Key(key)).Width(w).Height(vLineWidth).Shrink(0).Draw(func(p *ui.Painter, r ui.Rect) {
		s := p.Scale()
		y := float32(math.Round(float64(r.Y*s))) / s
		if !l.Bare {
			p.Fill(ui.Rect{X: r.X, Y: y, W: r.W, H: vLineWidth}, k.Line, 0)
		}
		now := p.Now()
		if l.moves() {
			p.AnimationFrame()
		}
		start, length, alpha := l.lineSpan(now.Sub(l.Epoch).Seconds())
		x0, x1 := max(start, 0), min(start+length, 1)
		if x1 <= x0 || alpha <= 0 {
			return
		}
		color := k.Live
		if l.Quiet {
			color = k.Text2
		}
		bright := color.Alpha(float32(alpha))
		seg := ui.Rect{X: r.X + r.W*float32(x0), Y: y, W: r.W * float32(x1-x0), H: vLineWidth}
		g := ui.LinearGradient{Angle: 90, Stops: []ui.GradientStop{
			{Color: bright.Alpha(0), At: 0}, {Color: bright, At: 0.3}, {Color: bright, At: 0.7}, {Color: bright.Alpha(0), At: 1},
		}}
		if l.Mode == lineFill {
			// From the left, the head a little brighter.
			g.Stops = []ui.GradientStop{{Color: bright.Alpha(0.35), At: 0}, {Color: bright, At: 0.9}, {Color: bright, At: 1}}
		}
		p.FillGradient(seg, g, 0)
		if l.Mode == lineFill && x1 > 0 {
			head := min(6, seg.W)
			p.Fill(ui.Rect{X: seg.X + seg.W - head, Y: y, W: head, H: vLineWidth}, color, 0)
		}
	})
}

// glowWords draws text in the secondary colour with a band of the line's
// green passing over it once every vSweep since epoch: something
// whose result is not there yet is under way. Still, without motion.
func glowWords(c *ui.Context, key any, text string, size float32, weight int, epoch time.Time, motion bool) ui.Element {
	k := tok(c.Theme())
	span := func(t string) ui.Span { return ui.Span{Text: t, Size: size, Weight: weight} }
	w, h := c.MeasureText(0, span(text))
	runes := []rune(text)
	// Where each letter's middle is, measured once.
	mids := make([]float32, len(runes))
	prev := float32(0)
	for i := range runes {
		end, _ := c.MeasureText(0, span(string(runes[:i+1])))
		mids[i] = (prev + end) / 2
		prev = end
	}
	return ui.Box(c.Key(key)).Size(w, h).Shrink(0).Label(text).Draw(func(p *ui.Painter, r ui.Rect) {
		if !motion {
			p.RichText(r.X, r.Y, 0, ui.Span{Text: text, Size: size, Weight: weight, Color: k.Text2})
			return
		}
		p.AnimationFrame()
		u := float32(math.Mod(p.Now().Sub(epoch).Seconds()/vSweep.Seconds(), 1))
		band := -0.3*w + 1.6*w*vEaseSwell(u)
		reach := max(w*0.25, size*2)
		spans := make([]ui.Span, len(runes))
		for i, ch := range runes {
			glow := max(0, 1-abs32(mids[i]-band)/reach)
			spans[i] = ui.Span{Text: string(ch), Size: size, Weight: weight, Color: k.Text2.Mix(k.Live, glow)}
		}
		p.RichText(r.X, r.Y, 0, spans...)
	})
}

// softPaper raises e, a card, as paper settling onto the screen (0.6 s;
// from 18 DIPs lower, tipped back 16°, turned −1.2°, slanted −3° and
// blurred 3, with one small sway on the way); since is how long the card
// has shown. Without motion it only fades in, in vInstant.
func softPaper(c *ui.Context, e ui.Element, since time.Duration, motion bool) ui.Element {
	if !motion {
		a := float32(min(since.Seconds()/vInstant.Seconds(), 1))
		if a < 1 {
			c.After(frameTime)
		}
		return e.Opacity(a)
	}
	u := float32(min(since.Seconds()/vMorph.Seconds(), 1))
	if u >= 1 {
		return e
	}
	c.After(frameTime)
	q := 1 - vEaseStandard(u)
	sway := 0.5 * float32(math.Sin(2*math.Pi*float64(u))) * q
	return e.TransformOrigin(0.5, 1).
		Translate(0, 18*q).RotateX(16*q).Perspective(900).
		Rotate(-1.2*q+sway).Skew(-3*q, 0).
		Blur(3 * q).Opacity(min(1, u*2.5))
}

// wordsComing is what streaming text in a view keeps between frames: the
// text so far and when each of its words came (wordsIn).
type wordsComing struct {
	text string
	came []time.Time
}

// wordTime is how long a word takes to come in.
const wordTime = 300 * time.Millisecond

// wordsIn draws streaming text, each new word fading in over wordTime as
// it comes (MyGo blurs elements, not a
// run of text, so it only fades in). Text that does not go on from the
// last frame's starts again. Without motion, words fade in over vInstant.
func wordsIn(c *ui.Context, w *wordsComing, text string, size float32, color ui.Color, motion bool) ui.Element {
	now := c.Now()
	words := splitWords(text)
	if !strings.HasPrefix(text, w.text) {
		w.came = nil
	}
	old := len(splitWords(w.text))
	if len(w.came) > old {
		w.came = w.came[:old]
	}
	for len(w.came) < len(words) {
		w.came = append(w.came, now)
	}
	w.text = text
	in := wordTime
	if !motion {
		in = vInstant
	}
	spans := make([]ui.Span, len(words))
	moving := false
	for i, word := range words {
		a := float32(min(now.Sub(w.came[i]).Seconds()/in.Seconds(), 1))
		moving = moving || a < 1
		spans[i] = ui.Span{Text: word, Size: size, Color: color.Alpha(vEaseStandard(a))}
	}
	if moving {
		c.After(frameTime)
	}
	return ui.RichText(c, spans...).Label(text)
}

// splitWords splits text into the pieces that come in one by one: a word
// with the spaces after it, or one Han, kana or Hangul letter.
func splitWords(text string) []string {
	var words []string
	start := 0
	runes := []rune(text)
	for i := 0; i < len(runes); i++ {
		if cjk(runes[i]) {
			if start < i {
				words = append(words, string(runes[start:i]))
			}
			words = append(words, string(runes[i]))
			start = i + 1
			continue
		}
		if unicode.IsSpace(runes[i]) && (i+1 == len(runes) || !unicode.IsSpace(runes[i+1])) {
			words = append(words, string(runes[start:i+1]))
			start = i + 1
		}
	}
	if start < len(runes) {
		words = append(words, string(runes[start:]))
	}
	return words
}

func cjk(r rune) bool {
	return unicode.In(r, unicode.Han, unicode.Hiragana, unicode.Katakana, unicode.Hangul)
}
