package ui

import "time"

// The motion of controls: what the pointer holds down gives way at once,
// what appears slows down as it arrives, and what goes speeds up and is
// gone sooner.
const (
	pressDown  = 80 * time.Millisecond
	pressUp    = 160 * time.Millisecond
	popupEnter = 180 * time.Millisecond
	popupExit  = 120 * time.Millisecond
	popupScale = 0.96
	popupRise  = 2
)

var (
	easeArrive = CubicBezier(.22, 1, .36, 1)
	easeLeave  = CubicBezier(.4, 0, 1, 1)
)

// pressable makes e show the press on it, as the theme says.
func (e *node) pressable() {
	e.presses = true
	if d := e.c.theme.ButtonFade; d > 0 {
		e.Transition(ElementTransition{Duration: d, Ease: easeArrive, Colors: true})
	}
}

// held reports whether the pointer holds e down and is still on it: as
// Pressed, without asking for a frame.
func (e *node) held() bool {
	s, rt := e.st, e.c.rt
	return s.pressed && !e.disabled() && rt.contains(s, Rect{s.x, s.y, s.w, s.h}, rt.pointerX, rt.pointerY)
}

// showPress poses a button as it is held down or let go, as the frame
// commits.
func (rt *engine) showPress(e *node) {
	t := e.c.theme
	if t.PressScale <= 0 || t.PressWidth > 0 && e.w > t.PressWidth {
		return
	}
	held := e.held() && !rt.preferences().ReduceMotion
	if !held && e.st.pose == nil {
		return // never pressed
	}
	if held && e.st.pose == nil {
		// It starts at its size, not at the pressed one.
		e.st.pose = &poseRec{frame: rt.frame - 1}
		e.st.pose.ch[2] = channel{value: 1, target: 1, at: rt.c.now}
	}
	if held {
		e.AnimatePose(Pose{Scale: t.PressScale}, Animation{Duration: pressDown, Ease: easeArrive})
	} else {
		e.AnimatePose(Pose{}, Animation{Duration: pressUp, Ease: easeArrive})
	}
}

// popupTransition is how a popup of the theme's look comes from what
// opened it, and goes.
func popupTransition() ElementTransition {
	from := &Motion{Y: -popupRise, Scale: popupScale}
	return ElementTransition{Duration: popupEnter, Ease: easeArrive, Colors: true, Enter: from, Exit: from,
		ExitAnimation: &Animation{Duration: popupExit, Ease: easeLeave}}
}
