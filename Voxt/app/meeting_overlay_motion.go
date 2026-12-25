package main

// How the meeting card goes from one size to the next: folding, unfolding,
// and as it gets more lines. Its window has the larger size meanwhile, and
// the face goes there inside it, its bottom right corner still.

import (
	"time"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

type meetingFaceMotion struct {
	from, to [2]float32
	at       time.Time // zero: the face is at to
	dur      time.Duration
	row      bool // to is a row alone
	turn     int
}

// size is the face's at now.
func (f *meetingFaceMotion) size(now time.Time) [2]float32 {
	if f.at.IsZero() {
		return f.to
	}
	part := easeOut(min(1, max(0, float32(now.Sub(f.at).Seconds()/f.dur.Seconds()))))
	return [2]float32{f.from[0] + (f.to[0]-f.from[0])*part, f.from[1] + (f.to[1]-f.from[1])*part}
}

// head heads for a face w by h and says whether it set out anew. still: it is
// there at once. A pill opens and closes under the pointer at once: a face
// on its way there is on and off the pointer by turns.
func (f *meetingFaceMotion) head(now time.Time, w, h int, row, still bool) bool {
	to := [2]float32{float32(w), float32(h)}
	if still || f.to == [2]float32{} || row && f.row {
		f.to, f.at, f.row = to, time.Time{}, row
		return false
	}
	if to == f.to {
		return false
	}
	f.from, f.to, f.at, f.dur = f.size(now), to, now, motionBase
	if row != f.row {
		f.dur = motionPanel
	}
	f.row = row
	f.turn++
	return true
}

// room is model with room for the face on its way.
func (f *meetingFaceMotion) room(model meetingOverlayModel) meetingOverlayModel {
	if f.at.IsZero() {
		return model
	}
	model.Moving = true
	model.FaceW, model.FaceH = max(model.FaceW, int(f.from[0]+.5)), max(model.FaceH, int(f.from[1]+.5))
	return model.window()
}

// moveMeetingFace is model while the face goes to its size.
func (a *app) moveMeetingFace(model meetingOverlayModel) meetingOverlayModel {
	face := &a.meetOvUI.face
	strip := a.meetOvView.Shape == meetingShapeStrip
	still := !a.overlayMotion() || !a.meetOvShown || a.meetOvDragging || strip || a.meetOvStrip
	if face.head(time.Now(), model.FaceW, model.FaceH, model.Radius == meetingPillRadius, still) {
		turn := face.turn
		a.fadeSteps(face.dur, func(part float64) {
			if face.turn != turn || face.at.IsZero() || a.meetOvWin == nil {
				return
			}
			if part >= 1 {
				face.at = time.Time{}
				a.syncMeetingOverlay()
				return
			}
			a.meetOvWin.SetVibrancyStyle(a.meetingBlur(a.meetOvModel))
			a.meetOvWin.Invalidate()
		})
	}
	return face.room(model)
}

// meetingBlur is the material under the face as it is now; the menu draws
// its own.
func (a *app) meetingBlur(model meetingOverlayModel) mygo.VibrancyStyle {
	top, bottom, w, h := float64(layout.Pad), float64(layout.Pad), float64(model.FaceW), float64(model.FaceH)
	if a.meetOvUI.menuBelow {
		bottom += float64(model.MenuH)
	} else {
		top += float64(model.MenuH)
	}
	if model.Moving {
		size := a.meetOvUI.face.size(time.Now())
		w = float64(size[0])
		top += h - float64(size[1])
		h = float64(size[1])
	}
	return mygo.VibrancyStyle{Top: top, Right: layout.Pad, Bottom: bottom, Left: float64(model.Width-layout.Pad) - w,
		Radius: min(float64(model.Radius), h/2), Dark: a.prefs.Overlay.Dark, Light: !a.prefs.Overlay.Dark}
}

// meetingMenuShown is a menu as it was drawn last, while it goes.
type meetingMenuShown struct {
	menu  meetingMenu
	state meetingOverlayViewState
}

// closeMeetingMenuSlowly keeps the menu that just closed for as long as it
// takes to fade; a menu that opens takes its place at once.
func (a *app) closeMeetingMenuSlowly() {
	local := &a.meetOvUI
	if local.menu != meetingMenuNone {
		local.open, local.leaving = meetingMenuShown{menu: local.menu, state: a.meetOvView}, meetingMenuShown{}
		return
	}
	if local.open.menu == meetingMenuNone {
		return
	}
	local.leaving, local.open = local.open, meetingMenuShown{}
	if !a.overlayMotion() || !a.meetOvShown {
		local.leaving = meetingMenuShown{}
		return
	}
	a.later(motionLeave, func() {
		local.leaving = meetingMenuShown{}
		a.syncMeetingOverlay()
	})
}
