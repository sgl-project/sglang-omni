package main

// Where the voice panel is. The recording's bar, the notices, the result
// card, Ask and the task card have one place between them: the middle of the
// top edge (layout.Anchor), where the user dragged any of them, kept by
// screen (settings.Panel).

import (
	"math"
	"time"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/macx"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

const (
	// voiceSnap is how near the screen's centre line a panel let go goes to it.
	voiceSnap = 10
	// voiceDragLook is how often a held panel looks whether it was let go:
	// macOS says nothing when it is.
	voiceDragLook = 50 * time.Millisecond
)

// voiceHold is the panel while the user drags it: it stays under the
// pointer, over the screen's edge too, and opens the way it did.
type voiceHold struct {
	on, watched bool
	up          bool
	frame, area mygo.Rectangle
	aligned     voiceAlignment // what the frame lines up with
}

// voiceAlignment is what of the screen the panel lines up with: its centre
// line, its sides, its top or bottom.
type voiceAlignment struct{ centre, side, end bool }

func (a *app) voiceAlignedAt(frame, area mygo.Rectangle, up bool) voiceAlignment {
	in := a.onScreen(frame, area)
	return voiceAlignment{
		centre: math.Abs(layout.Settle(area, in, up).X-(float64(area.X)+float64(area.Width)/2)) <= voiceSnap,
		side:   in.X != frame.X, end: in.Y != frame.Y,
	}
}

// alignmentTick is what the user feels as the panel lines up; tests set it.
var alignmentTick = macx.AlignmentTick

// screenArea is display's work area, whose name it remembers for the place
// kept there.
func (a *app) screenArea(display mygo.Display) mygo.Rectangle {
	if a.screens == nil {
		a.screens = map[mygo.Rectangle]string{}
	}
	a.screens[display.WorkArea] = display.Label
	return display.WorkArea
}

// voiceAnchor is the panel's place in area, and whether its card opens up.
func (a *app) voiceAnchor(area mygo.Rectangle) (layout.Anchor, bool) {
	if a.hold.on {
		return layout.AnchorOf(a.hold.frame, a.hold.up), a.hold.up
	}
	at := layout.DefaultAnchor(area, a.prefs.Overlay)
	if place, ok := a.prefs.Panel.Place(a.screens[area]); ok {
		at = layout.Anchor{X: float64(area.X) + place.X*float64(area.Width), Y: float64(area.Y) + place.Y*float64(area.Height)}
	}
	return at, at.OpensUp(area)
}

// voiceFrame is the window's frame for a face of w by h in area.
func (a *app) voiceFrame(area mygo.Rectangle, w, h int) mygo.Rectangle {
	at, up := a.voiceAnchor(area)
	frame := at.Frame(up, w, h)
	if a.hold.on {
		return frame
	}
	return a.onScreen(frame, area)
}

// voiceOpensDown says whether the panel's card, and the menus at it, open
// down in area.
func (a *app) voiceOpensDown(area mygo.Rectangle) bool {
	_, up := a.voiceAnchor(area)
	return !up
}

// voiceRoom is the height a face has in area from the panel's place to the
// screen's edge.
func (a *app) voiceRoom(area mygo.Rectangle) int {
	at, up := a.voiceAnchor(area)
	if up {
		return int(at.Y) + layout.PillH - area.Y
	}
	return area.Y + area.Height - int(at.Y)
}

func (a *app) onScreen(frame, area mygo.Rectangle) mygo.Rectangle {
	frame.X = min(max(frame.X, area.X-layout.Pad), area.X+area.Width-frame.Width+layout.Pad)
	frame.Y = min(max(frame.Y, area.Y-layout.Pad), area.Y+area.Height-frame.Height+layout.Pad)
	return frame
}

// holdVoice takes a window the user drags at frame, in area now; before
// this move it was in from.
func (a *app) holdVoice(frame, from, area mygo.Rectangle) {
	was := a.hold.aligned
	if !a.hold.on {
		_, a.hold.up = a.voiceAnchor(from)
		was = a.voiceAlignedAt(frame, area, a.hold.up) // where it was picked up
	}
	now := a.voiceAlignedAt(frame, area, a.hold.up)
	a.hold.aligned = now
	if now.centre && !was.centre || now.side && !was.side || now.end && !was.end {
		alignmentTick()
	}
	a.hold.on, a.hold.frame, a.hold.area = true, frame, area
	a.watchVoiceDrag()
}

func (a *app) watchVoiceDrag() {
	if a.hold.watched {
		return
	}
	a.hold.watched = true
	a.later(voiceDragLook, func() {
		a.hold.watched = false
		switch {
		case !a.hold.on:
		case overlayPointerDown():
			a.watchVoiceDrag()
		default:
			a.overlayDragged() // the last move may still be on its way
			a.boxDragged()
			a.releaseVoice()
		}
	})
}

// releaseVoice keeps the place of a panel let go, on the screen and on its
// centre line when near.
func (a *app) releaseVoice() {
	if !a.hold.on {
		return
	}
	hold := a.hold
	a.hold = voiceHold{watched: hold.watched}
	a.keepVoicePlace(hold.frame, hold.area, hold.up, true)
	if a.overlayNative() {
		a.post(a.voicePlaced)
	}
}

// keepVoicePlace saves where the window at frame has the panel; drag: it
// was dragged there, not resized.
func (a *app) keepVoicePlace(frame, area mygo.Rectangle, up, drag bool) {
	if area.Width <= 0 || area.Height <= 0 {
		return
	}
	at := layout.Settle(area, a.onScreen(frame, area), up)
	if centre := float64(area.X) + float64(area.Width)/2; drag && math.Abs(at.X-centre) <= voiceSnap {
		at.X = centre
	}
	moved := a.prefs.Panel.Moved(a.screens[area], settings.PanelPlace{
		X: (at.X - float64(area.X)) / float64(area.Width),
		Y: (at.Y - float64(area.Y)) / float64(area.Height),
	})
	a.updateSettings(func(s *settings.Settings) { s.Panel = moved })
}

// resetVoicePlace puts the panel back where Settings has it, on every screen.
func (a *app) resetVoicePlace() {
	a.hold = voiceHold{watched: a.hold.watched}
	a.updateSettings(func(s *settings.Settings) { s.Panel = settings.Panel{} })
	a.voicePlaced()
}

// voicePlaced moves the windows on screen to the panel's place.
func (a *app) voicePlaced() {
	a.overlayRestyle()
	a.syncTaskPanel()
}
