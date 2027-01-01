package main

// Every card (the answer card and the recording bar's lines, the Rewrite card, the task card) is a
// floating window around a face. What cards share works on a floatingCard, so a
// card gets it by being one: resizing from the edges and corners (wall
// 145), the edges a press holds following the pointer, the others staying
// where they are, and the size saved for the card when it lets go.

import (
	"slices"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// floatingCard is one kind of card, as the shared behaviour needs it.
type floatingCard interface {
	resizing() *cardResize                   // the resize in progress
	face() (window mygo.Rectangle, w, h int) // the window now, and its face's size
	minFace() (w, h int)                     // the smallest face a resize leaves
	sizeKey() string                         // its size's key in Features.CardFrames; "" saves none
	placed(window mygo.Rectangle)            // keeps the card where the resize left it
	sync()                                   // puts the window where the state says
}

// The card's edges a resize handle holds.
const (
	cardEdgeLeft uint8 = 1 << iota
	cardEdgeRight
	cardEdgeTop
	cardEdgeBottom

	cardEdgesAll = cardEdgeLeft | cardEdgeRight | cardEdgeTop | cardEdgeBottom
)

// cardResizeBodyMin is the least text a resized card keeps.
const cardResizeBodyMin = 40

// cardResize is a resize of a card in progress.
type cardResize struct {
	edges  uint8
	key    string         // the card's sizeKey then: its window may show another card before the press lets go
	from   mygo.Rectangle // the window when the press began
	w, h   int            // the face then
	start  mygo.Point     // the pointer on the screen then
	dx, dy float32        // the pointer's travel, where there is no screen (tests)
	frame  settings.CardFrame

	wide, high bool // the pointer changed the width, the height: a click on an edge changes neither
}

// overlayCursor is the pointer on the screen. The window moves under the
// pointer as a left or top edge follows it, so the travel is measured on
// the screen, not in the window.
var overlayCursor = func() mygo.Point { return mygo.Screen.CursorScreenPoint() }

// resizeCardBy follows a press on c's edges; dx and dy are the pointer's
// travel in the window since the last frame.
func (a *app) resizeCardBy(c floatingCard, edges uint8, dx, dy float32) {
	native, r := a.overlayNative(), c.resizing()
	if r.edges == 0 {
		window, w, h := c.face()
		*r = cardResize{edges: edges, key: c.sizeKey(), from: window, w: w, h: h}
		if native {
			r.start = overlayCursor()
		}
	}
	moveX, moveY := int(r.dx+dx), int(r.dy+dy)
	r.dx, r.dy = r.dx+dx, r.dy+dy
	if native {
		p := overlayCursor()
		scale := a.prefs.Appearance.Scale
		moveX = cardUnits(p.X-r.start.X, scale)
		moveY = cardUnits(p.Y-r.start.Y, scale)
	}
	w, h := r.w, r.h
	switch {
	case r.edges&cardEdgeLeft != 0:
		w -= moveX
	case r.edges&cardEdgeRight != 0:
		w += moveX
	}
	switch {
	case r.edges&cardEdgeTop != 0:
		h -= moveY
	case r.edges&cardEdgeBottom != 0:
		h += moveY
	}
	r.wide, r.high = w != r.w, h != r.h
	minW, minH := c.minFace()
	r.frame = settings.CardFrame{W: r.w, H: r.h}
	if r.wide {
		r.frame.W = max(w, minW)
	}
	if r.high {
		r.frame.H = max(h, minH)
	}
	c.sync()
}

// endCardResizeOf saves c's new size and place when the press lets go.
func (a *app) endCardResizeOf(c floatingCard) {
	r := c.resizing()
	if r.edges == 0 {
		return
	}
	window, w, h := c.face()
	key, wide, high := r.key, r.wide, r.high
	if !high { // the height of its content now, not one the user chose
		h = a.prefs.Features.CardFrames[key].H
	}
	*r = cardResize{}
	if key == c.sizeKey() && (wide || high) {
		if key != "" {
			a.saveCardFrame(key, settings.CardFrame{W: w, H: h}, wide)
		}
		c.placed(window)
	}
	c.sync()
}

// setCardFrame saves frame as the size of key's cards.
func (a *app) setCardFrame(key string, frame settings.CardFrame) {
	a.saveCardFrame(key, frame, true)
}

func (a *app) saveCardFrame(key string, frame settings.CardFrame, changedWidth bool) {
	// Taken now: updateSettings runs this again on another goroutine.
	kind := key
	if key == recordingSizeKey {
		kind = string(a.sess.Kind) // the bar is this feature's now
	}
	a.updateSettings(func(s *settings.Settings) {
		if s.Features.CardFrames == nil {
			s.Features.CardFrames = map[string]settings.CardFrame{}
		}
		frames := s.Features.CardFrames
		voice := slices.Contains(voiceSizeKeys, key)
		if w := frames[key].W; !changedWidth && (w > 0 || key == recordingSizeKey) {
			frame.W = w // the bar's own width follows its text until it is dragged
		}
		if !changedWidth || !voice && key != "task" {
			frames[key] = frame
			return
		}
		set := func(key string, w int) {
			saved := frames[key]
			saved.W = w
			frames[key] = saved
		}
		rewrite := string(store.KindRewrite)
		switch {
		case key == "task":
			frames[key] = frame
			if s.Features.SessionsOn && ownSize(s.Features, rewrite) {
				set(rewrite, frame.W)
			}
		case ownSize(s.Features, kind):
			frames[key] = settings.CardFrame{W: frames[key].W, H: frame.H}
			set(kind, frame.W)
		default:
			frames[key] = frame
			for _, other := range voiceSizeKeys {
				if _, ok := frames[other]; ok && !ownSize(s.Features, other) {
					set(other, frame.W)
				}
			}
			if frames["task"].W > 0 && s.Features.SessionsOn {
				set("task", frame.W)
			}
		}
	})
}

// resizedFrame keeps the edges a resize does not hold where they were
// when it began.
func (r cardResize) resizedFrame(frame mygo.Rectangle) mygo.Rectangle {
	frame.X, frame.Y = r.from.X, r.from.Y
	if r.edges&cardEdgeLeft != 0 {
		frame.X = r.from.X + r.from.Width - frame.Width
	}
	if r.edges&cardEdgeTop != 0 {
		frame.Y = r.from.Y + r.from.Height - frame.Height
	}
	return frame
}
