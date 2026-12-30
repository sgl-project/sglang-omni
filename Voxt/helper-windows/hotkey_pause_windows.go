//go:build windows

package main

// hotkey.pause on Windows, as the Mac helper's HotkeyPause: while the app
// records a shortcut in Settings, the shortcuts already bound fire nothing.
// Every key passes through while paused; resuming waits until no key or
// button is down, so what ended the recording starts nothing.

import (
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

var procGetAsyncKeyState = user32.NewProc("GetAsyncKeyState")

// hotkeyPauseGate orders the requests by sequence; a resume starts a turn
// that the release of every key ends.
type hotkeyPauseGate struct {
	paused   bool
	turn     int
	sequence int
}

// apply reports whether p changes the gate. A resume leaves paused on
// until resume(turn).
func (gate *hotkeyPauseGate) apply(p proto.HotkeyPauseParams) bool {
	if p.Sequence <= gate.sequence {
		return false
	}
	gate.sequence = p.Sequence
	if !p.Paused && !gate.paused {
		return false
	}
	gate.paused = true
	gate.turn++
	return true
}

func (gate *hotkeyPauseGate) resume(turn int) {
	if turn == gate.turn {
		gate.paused = false
	}
}

const (
	hotkeyResumePoll  = 20 * time.Millisecond
	hotkeyResumeTries = 500 // 10 s: a key Windows says is down that long lost its release
)

// pause applies p on the event loop's thread, where the hooks run.
func (manager *windowsHotkeys) pause(p proto.HotkeyPauseParams) {
	manager.loop.callAndWait(func() {
		if !manager.pauseGate.apply(p) {
			return
		}
		manager.recognizer.reset()
		manager.armTimer()
		if p.Paused {
			// A key RegisterHotKey holds never reaches another window, so
			// Settings could not record a shortcut that is already bound.
			manager.unregisterBindings()
		} else {
			manager.resumeWhenReleased(manager.pauseGate.turn, 0)
		}
	})
}

// resumeWhenReleased ends the turn once no key or button is held. Event
// loop thread.
func (manager *windowsHotkeys) resumeWhenReleased(turn, tries int) {
	if manager.pauseGate.turn != turn {
		return // paused again, or resumed anew
	}
	if tries < hotkeyResumeTries && manager.keysHeld() {
		time.AfterFunc(hotkeyResumePoll, func() {
			manager.loop.call(func() { manager.resumeWhenReleased(turn, tries+1) })
		})
		return
	}
	manager.pauseGate.resume(turn)
	manager.registerBindings()
	manager.recognizer.reset()
	manager.physicalKeys = make(map[uint16]bool)
	manager.physicalModifiers = make(map[modifierMask]bool)
}

// keysHeldNow reports whether a key or mouse button is physically down
// (GetAsyncKeyState's high bit), Caps, Num and Scroll Lock aside.
func keysHeldNow() bool {
	for key := uintptr(1); key < 0xFF; key++ {
		switch key {
		case 0x14, 0x90, 0x91: // Caps Lock, Num Lock, Scroll Lock
			continue
		}
		state, _, _ := procGetAsyncKeyState.Call(key)
		if state&0x8000 != 0 {
			return true
		}
	}
	return false
}
