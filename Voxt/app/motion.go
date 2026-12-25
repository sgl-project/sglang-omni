package main

// How things move, on every surface (docs/motion.md): four lengths and two
// curves. A control gives way as it is pressed and acts as it is let go;
// what appears comes from what opened it, and goes sooner than it came.

import (
	"time"

	"github.com/egoist/mygo/ui"
)

const (
	motionPress = 80 * time.Millisecond  // a control held down
	motionQuick = 160 * time.Millisecond // a colour under the pointer, a tooltip, the tick of Copy
	motionBase  = 240 * time.Millisecond // a switch, a segmented control
	motionPanel = 420 * time.Millisecond // a card, a sheet

	// What goes takes less than what comes: a menu 180 and 120.
	motionMenu  = 180 * time.Millisecond
	motionLeave = 120 * time.Millisecond

	// pressScale is how large a control shows held down; one wider than
	// pressWidth is a row, which only darkens.
	pressScale = .965
	pressWidth = 180
	// copyMark is how long Copy shows its tick, and hintStagger how much
	// later each control of a row comes than the one before.
	copyMark    = 1300 * time.Millisecond
	hintStagger = 20 * time.Millisecond
	hintRise    = 3
	pillRise    = 4 // the recording's bar as it comes
)

var (
	easeOut = ui.CubicBezier(.22, 1, .36, 1) // what comes or grows
	easeIn  = ui.CubicBezier(.4, 0, 1, 1)    // what goes
)

// arrive is an animation of length d for what comes.
func arrive(d time.Duration) ui.Animation { return ui.Animation{Duration: d, Ease: easeOut} }

// comes is how an element appears from one place, and fades where it is as
// it goes.
func comes(d time.Duration, from ui.Motion) ui.ElementTransition {
	return ui.ElementTransition{Duration: d, Ease: easeOut, Colors: true, Enter: &from, Exit: &ui.Motion{},
		ExitAnimation: &ui.Animation{Duration: motionLeave, Ease: easeIn}}
}

// menuGrows is how a menu in a window of its own comes, from the corner of
// its button.
func menuGrows(e ui.Element, x, y float32) ui.Element {
	return e.TransformOrigin(x, y).Transition(ui.ElementTransition{Duration: motionMenu, Ease: easeOut, Colors: true, Enter: &ui.Motion{Y: 2 - 4*(1-y), Scale: .96}})
}

// menuMotion is a menu in a window of its own, whose window outlives it: it
// opened at one time and closed at another.
type menuMotion struct {
	opened, closed time.Time
	down           bool // it is under its button
}

// apply draws e as the menu is now, about its button's corner.
func (m *menuMotion) apply(c *ui.Context, e ui.Element) {
	part := func(since time.Time, d time.Duration) float32 {
		return min(1, max(0, float32(c.Now().Sub(since).Seconds()/d.Seconds())))
	}
	shown := float32(1)
	if !m.closed.IsZero() {
		shown = 1 - easeIn(part(m.closed, motionLeave))
	} else if !m.opened.IsZero() {
		shown = easeOut(part(m.opened, motionMenu))
	}
	if shown == 1 {
		return
	}
	c.After(frameTime)
	y, from := float32(1), float32(2)
	if m.down {
		y, from = 0, -2
	}
	scale := .96 + .04*shown
	e.TransformOrigin(.85, y).Opacity(shown).Scale(scale, scale).Translate(0, from*(1-shown))
}

// buttonFace gives a button its colour now: at rest, under the pointer, or
// held down.
func buttonFace(b ui.Element, rest, over, down ui.Color) ui.Element {
	switch {
	case b.Pressed():
		rest = down
	case b.Hovered():
		rest = over
	}
	return b.Background(rest)
}

// pressedByKey shows b held down while a key does what it does.
func pressedByKey(b ui.Element, on bool) ui.Element {
	if on {
		b.AnimatePose(ui.Pose{Scale: pressScale}, arrive(motionPress))
	}
	return b
}

// slidingFace draws the chosen one's face under parts of track, sliding to
// the next one chosen.
func slidingFace(track ui.Element, parts []ui.Element, selected int, draw func(p *ui.Painter, r ui.Rect)) {
	if selected < 0 || selected >= len(parts) {
		return
	}
	at := min(max(track.AnimateTo("chosen", float32(selected), arrive(motionBase)), 0), float32(len(parts)-1))
	track.Draw(func(p *ui.Painter, _ ui.Rect) {
		from := int(at)
		a, b, k := parts[from].LayoutBounds(), parts[min(from+1, len(parts)-1)].LayoutBounds(), at-float32(from)
		draw(p, ui.Rect{X: a.X + (b.X-a.X)*k, Y: a.Y + (b.Y-a.Y)*k, W: a.W + (b.W-a.W)*k, H: a.H + (b.H-a.H)*k})
	})
}
