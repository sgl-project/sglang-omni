package main

import "github.com/egoist/mygo"

// cardDrag is how a card's window that sync places from where it is (the
// meeting card, the meeting-detected card) follows a drag, as the answer
// and Rewrite cards do (draggedBounds).
type cardDrag struct {
	frame    mygo.Rectangle // where sync last put the window
	dragging bool           // the user holds it
}

// place is the frame to give w and where w is now (at). want places the
// window from at; while the user holds it, it stays under the pointer and
// goes where want says once let go. AppKit's frame trails a dragged window:
// a frame from it pulled the card back toward where the drag began.
func (d *cardDrag) place(w draggedWindow, area mygo.Rectangle, want func(at mygo.Rectangle) mygo.Rectangle) (frame, at mygo.Rectangle) {
	at, _, d.dragging = draggedBounds(w, d.frame, d.dragging, area)
	frame = want(at)
	if d.dragging {
		frame.X, frame.Y = at.X, at.Y
	}
	d.frame = frame
	return frame, at
}
