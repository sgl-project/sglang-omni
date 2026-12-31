package main

// Where the voice panel is. The recording's bar, the notices, the result
// card, Ask and the task card have one place between them: the middle of the
// top edge (layout.Anchor), where the user dragged any of them, kept by
// screen (settings.Panel).

import (
	"math"
	"time"

	"github.com/egoist/mygo"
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
}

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
		return layout.AnchorOf(a.voiceAnchorFrame(a.hold.frame), a.hold.up), a.hold.up
	}
	at := layout.DefaultAnchor(area, a.prefs.Overlay)
	if place, ok := a.prefs.Panel.Place(a.screens[area]); ok {
		at = layout.Anchor{X: float64(area.X) + place.X*float64(area.Width), Y: float64(area.Y) + place.Y*float64(area.Height)}
	}
	return at, at.OpensUp(area)
}

// Layout anchors use screen DIPs with a fixed Pad around the visible face.
// A floating window instead scales its shadow along with the content. Give
// AnchorOf, Settle and Frame the same face on both sides of a drag or resize.
func (a *app) voiceAnchorFrame(frame mygo.Rectangle) mygo.Rectangle {
	scale := a.prefs.Appearance.Scale
	frame = scaledCardFrame(frame, scale)
	extra := scaledCardFrame(mygo.Rectangle{Width: layout.Pad}, scale).Width - layout.Pad
	frame.X += extra
	frame.Y += extra
	frame.Width -= 2 * extra
	frame.Height -= 2 * extra
	return frame
}

// voiceFrame is the window's frame for a face of w by h in area.
func (a *app) voiceFrame(area mygo.Rectangle, w, h int) mygo.Rectangle {
	at, up := a.voiceAnchor(area)
	frame := mygo.Rectangle{Width: w + 2*layout.Pad, Height: h + 2*layout.Pad}
	anchor := a.voiceAnchorFrame(frame)
	placed := at.Frame(up, anchor.Width-2*layout.Pad, anchor.Height-2*layout.Pad)
	frame.X, frame.Y = placed.X-anchor.X, placed.Y-anchor.Y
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
	// Card frames are stored in card units; their native windows are larger or
	// smaller by Appearance.Scale. Clamp the native frame, then keep the logical
	// position (scaledCardFrame leaves positions unchanged).
	scale := a.prefs.Appearance.Scale
	scaled := scaledCardFrame(frame, scale)
	pad := scaledCardFrame(mygo.Rectangle{Width: layout.Pad}, scale).Width
	clamp := func(at, size, start, room int) int {
		// Keep the usual shadow allowance where possible. On very small
		// screens the full scaled shadow can extend beyond the work area.
		allow := min(pad, max(layout.Pad, (size-room+1)/2))
		return min(max(at, start-allow), start+room-size+allow)
	}
	frame.X = clamp(frame.X, scaled.Width, area.X, area.Width)
	frame.Y = clamp(frame.Y, scaled.Height, area.Y, area.Height)
	return frame
}

// holdVoice takes a window the user drags at frame, in area now; before
// this move it was in from.
func (a *app) holdVoice(frame, from, area mygo.Rectangle) {
	if !a.hold.on {
		_, a.hold.up = a.voiceAnchor(from)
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
			a.panelMoved()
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
	at := layout.Settle(area, a.voiceAnchorFrame(a.onScreen(frame, area)), up)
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
