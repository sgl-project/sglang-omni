//go:build windows

package main

// screen.watch: tells the user's own input to the gate, which then lets no
// click through, and once per watch to the app (screen.userInput), as the Mac
// helper's InputWatch does. The hooks run on the event loop, beside the
// shortcuts' and screen.follow's.

import (
	"slices"
	"sync/atomic"
	"syscall"
	"unsafe"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

const (
	windowMouseWheel  = 0x020A
	windowMouseHWheel = 0x020E
)

type screenWatch struct {
	server           *helperServer
	gate             *pressGate
	keyboardCallback uintptr
	mouseCallback    uintptr
	// The hooks and ignore belong to the event loop.
	keyboardHook uintptr
	mouseHook    uintptr
	ignore       int
	// alive: input would be seen now.
	alive atomic.Bool
}

func newScreenWatch(server *helperServer, gate *pressGate) *screenWatch {
	w := &screenWatch{server: server, gate: gate}
	w.keyboardCallback = syscall.NewCallback(w.keyboardHookCallback)
	w.mouseCallback = syscall.NewCallback(w.mouseHookCallback)
	return w
}

// set starts a new watch or ends it, in the order of the calls.
func (w *screenWatch) set(p proto.ScreenWatchParams) *proto.Error {
	var failed error
	w.server.events.callAndWait(func() {
		w.gate.watch(false)
		w.alive.Store(false)
		w.unhookOnThread()
		if !p.On {
			return
		}
		w.ignore = p.Ignore
		if w.keyboardHook, failed = setLowLevelHook(hotkeyKeyboardLL, w.keyboardCallback); failed != nil {
			return
		}
		if w.mouseHook, failed = setLowLevelHook(hotkeyMouseLL, w.mouseCallback); failed != nil {
			w.unhookOnThread()
			return
		}
		w.alive.Store(true)
		w.gate.watch(true)
	})
	if failed != nil {
		return proto.Errorf(proto.CodeInternal, "Windows did not let Voxt watch the keyboard and the mouse: %v", failed)
	}
	return nil
}

func (w *screenWatch) unhookOnThread() {
	for _, hook := range []*uintptr{&w.keyboardHook, &w.mouseHook} {
		if *hook != 0 {
			procUnhookWindowsHookEx.Call(*hook)
			*hook = 0
		}
	}
}

// keyboardHookCallback: a key goes to the window in front. Keys that alone press
// nothing do not count: Voxt's own shortcuts are made of them.
func (w *screenWatch) keyboardHookCallback(code int32, message uintptr, dataPointer unsafe.Pointer) uintptr {
	if code >= 0 && dataPointer != nil && w.gate.waiting() && userKey(message, *(*lowLevelKeyboardData)(dataPointer)) {
		if _, front := frontWindow(); w.ignore == 0 || front != w.ignore {
			w.userInput()
		}
	}
	return callNextHook(code, message, dataPointer)
}

// userKey reports whether a key event is the user's press of a key that does
// something.
func userKey(message uintptr, data lowLevelKeyboardData) bool {
	return (message == windowKeyDown || message == windowSystemKeyDown) && !skipsShortcuts(data.extraInfo) &&
		!slices.Contains(screenModifierKeys, data.virtualKey)
}

// mouseHookCallback: a click or a turn of the wheel goes to the window under the pointer.
func (w *screenWatch) mouseHookCallback(code int32, message uintptr, dataPointer unsafe.Pointer) uintptr {
	if code >= 0 && dataPointer != nil && w.gate.waiting() {
		switch message {
		case windowLeftButtonDown, windowRightButtonDown, windowMiddleButtonDown, windowXButtonDown, windowMouseWheel, windowMouseHWheel:
			data := (*lowLevelMouseData)(dataPointer)
			if !skipsShortcuts(data.extraInfo) && (w.ignore == 0 || windowOwnerAt(data.pointX, data.pointY) != w.ignore) {
				w.userInput()
			}
		}
	}
	return callNextHook(code, message, dataPointer)
}

// userInput tells the app once per watch, off the hook.
func (w *screenWatch) userInput() {
	if w.gate.userInput() {
		go w.server.notify(proto.MethodScreenUserInput, proto.Empty{})
	}
}
