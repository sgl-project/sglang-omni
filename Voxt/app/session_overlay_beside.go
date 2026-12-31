package main

import (
	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// besideGuestKind says an external dictation or translation feature
// (never Rewrite itself).
func besideGuestKind(kind store.Kind) bool {
	return kind == store.KindTranscribe || kind == store.KindTranslate
}

// guestBesideBox reports an external Transcribe or Translate recording or
// working beside an open Rewrite box: the box keeps its own window and
// the session draws its bar in the overlay window instead of taking
// the box's place. Dictation into the box itself is not beside it.
func (a *app) guestBesideBox() bool {
	s := a.sess
	return a.box.open && s.State.Live() && besideGuestKind(s.Kind) && s.ID != a.boxDictationID && !s.Try && !s.Task && !s.Note
}

// rewriteBeside says a Rewrite box, a Rewrite card or this slot's Rewrite
// answer in the background is on screen for an external Transcribe or
// Translate to run beside without taking its place.
func (a *app) rewriteBeside() bool {
	return a.box.open || a.answer.open && a.answer.kind == store.KindRewrite ||
		a.bgID != "" && a.bgSlot == a.slot && a.bgSess.Kind == store.KindRewrite
}

// besideCardFrame is where the Ask card showing beside a dictation's bar
// sits, and whether it shows at all. Tests have no native window, so they
// read the frame the window would take.
func (a *app) besideCardFrame() (mygo.Rectangle, bool) {
	if !(a.box.open && a.box.shown && !a.taskInFront() && !(a.answer.inserting && a.boxAnswered()) && !(a.answer.open && !a.boxAnswered())) ||
		a.overlayNative() && !a.box.winShown {
		return mygo.Rectangle{}, false
	}
	if a.box.winShown {
		return a.box.frame, true
	}
	area := a.box.area
	if area.Width == 0 || area.Height == 0 {
		area = a.ov.area
	}
	w, h := a.boxFace()
	return a.voiceFrame(area, w, h), true
}

// besidePillFrame puts a recording bar clear of the card beside it: above
// a card opening up from a bottom anchor, below one opening down, on the
// card's other side when the clamped spot overlaps, and on the roomier side
// when neither has room: on the screen there, over a part of the card.
func (a *app) besidePillFrame(frame, card mygo.Rectangle, area mygo.Rectangle) mygo.Rectangle {
	if frame.X >= card.X+card.Width || card.X >= frame.X+frame.Width {
		return frame
	}
	clamp := func(y int) mygo.Rectangle {
		f := frame
		f.Y = y
		return a.onScreen(f, area)
	}
	covers := func(f mygo.Rectangle) bool {
		return f.X < card.X+card.Width && card.X < f.X+f.Width && f.Y < card.Y+card.Height && card.Y < f.Y+f.Height
	}
	y, other := card.Y+card.Height, card.Y-frame.Height
	if !a.voiceOpensDown(area) {
		y, other = other, y
	}
	if f := clamp(y); !covers(f) {
		return f
	}
	if f := clamp(other); !covers(f) {
		return f
	}
	if card.Y-area.Y >= area.Y+area.Height-(card.Y+card.Height) {
		return clamp(card.Y - frame.Height)
	}
	return clamp(card.Y + card.Height)
}
