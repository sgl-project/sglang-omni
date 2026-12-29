//go:build windows

package main

import (
	"fmt"
	"slices"
	"syscall"
	"unsafe"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

const (
	// sgliveInputMarker is SGLive's mark on its input, "SGLive" in ASCII (MARKER in
	// examples/sglive/gateway/desktop/windows_input.py).
	sgliveInputMarker = 0x53474C697665

	inputMouse           = 0
	mouseEventLeftUp     = 0x0004
	keyEventExtendedKey  = 0x0001
	keyboardHookExtended = 0x01
	virtualKeyPacket     = 0xe7 // a character that no key types
)

type mouseInput struct {
	deltaX    int32
	deltaY    int32
	mouseData uint32
	flags     uint32
	timeStamp uint32
	extraInfo uintptr
}

type mouseEvent struct {
	kind  uint32
	mouse mouseInput
}

type heldKey struct {
	virtualKey uint16
	scanCode   uint16
	extended   bool
}

// inputFollow is screen.follow: what SGLive holds down, so that it can be released
// when its process is gone. Windows does not say which process sent an event, so
// SGLive marks its own. Its fields belong to the event loop.
type inputFollow struct {
	server           *helperServer
	keyboardCallback uintptr
	mouseCallback    uintptr
	keyboardHook     uintptr
	mouseHook        uintptr
	pid              int // 0 while it follows nothing

	keys        []heldKey // SGLive's, in the order they went down
	button      bool
	otherKeys   map[uint16]bool // everybody else's, the user first of all
	otherButton bool
	pressed     map[uint16]bool // the keys that SGLive was the last to press
}

func newInputFollow(server *helperServer) *inputFollow {
	follow := &inputFollow{server: server}
	follow.forget()
	follow.keyboardCallback = syscall.NewCallback(follow.keyboardHookCallback)
	follow.mouseCallback = syscall.NewCallback(follow.mouseHookCallback)
	return follow
}

// set follows process pid, or ends that and releases what it still holds.
func (follow *inputFollow) set(params proto.ScreenFollowParams) (released int, err error) {
	var keys []heldKey
	var button bool
	follow.server.events.callAndWait(func() {
		if !params.On {
			if follow.pid == params.PID {
				follow.unhookOnThread()
				keys, button = follow.release()
				follow.forget()
			}
			return
		}
		follow.unhookOnThread()
		follow.forget()
		if err = follow.hookOnThread(); err == nil {
			follow.pid = params.PID
			follow.server.hotkeys.hookAgainOnThread()
		}
	})
	if err != nil {
		return 0, err
	}
	// Not on the event loop: it has to answer the hooks meanwhile.
	return sendRelease(keys, button)
}

func (follow *inputFollow) hookOnThread() (err error) {
	if follow.keyboardHook, err = setLowLevelHook(hotkeyKeyboardLL, follow.keyboardCallback); err != nil {
		return err
	}
	if follow.mouseHook, err = setLowLevelHook(hotkeyMouseLL, follow.mouseCallback); err != nil {
		follow.unhookOnThread()
	}
	return err
}

func (follow *inputFollow) unhookOnThread() {
	for _, hook := range []*uintptr{&follow.keyboardHook, &follow.mouseHook} {
		if *hook != 0 {
			procUnhookWindowsHookEx.Call(*hook)
			*hook = 0
		}
	}
	follow.pid = 0
}

func sendRelease(keys []heldKey, button bool) (int, error) {
	err := sendKeyboardEvents(releaseEvents(keys))
	count := len(keys)
	if button {
		count++
		event := mouseEvent{kind: inputMouse, mouse: mouseInput{flags: mouseEventLeftUp, extraInfo: helperInputMarker}}
		if sent, _, callErr := procSendInput.Call(1, uintptr(unsafe.Pointer(&event)), unsafe.Sizeof(event)); sent != 1 && err == nil {
			err = fmt.Errorf("SendInput of the mouse button: %w", callErr)
		}
	}
	return count, err
}

func (follow *inputFollow) forget() {
	follow.keys, follow.button, follow.otherButton = nil, false, false
	follow.otherKeys, follow.pressed = make(map[uint16]bool), make(map[uint16]bool)
}

// release is what SGLive holds and nobody else does.
func (follow *inputFollow) release() (keys []heldKey, button bool) {
	for _, key := range follow.keys {
		if !follow.otherKeys[key.virtualKey] {
			keys = append(keys, key)
		}
	}
	return keys, follow.button && !follow.otherButton
}

// releaseEvents lets go of keys, the last one first, as a hand does with a chord.
func releaseEvents(keys []heldKey) []keyboardEvent {
	var events []keyboardEvent
	for _, key := range slices.Backward(keys) {
		event := keyEvent(key.virtualKey, keyEventKeyUp)
		event.keyboard.scanCode = key.scanCode
		if key.extended {
			event.keyboard.flags |= keyEventExtendedKey
		}
		events = append(events, event)
	}
	return events
}

func (follow *inputFollow) keyboardHookCallback(code int32, message uintptr, dataPointer unsafe.Pointer) uintptr {
	if code < 0 || dataPointer == nil {
		return callNextHook(code, message, dataPointer)
	}
	data := (*lowLevelKeyboardData)(dataPointer)
	key := heldKey{virtualKey: uint16(data.virtualKey), scanCode: uint16(data.scanCode), extended: data.flags&keyboardHookExtended != 0}
	isKey := func(held heldKey) bool { return held.virtualKey == key.virtualKey }
	switch message {
	case windowKeyDown, windowSystemKeyDown:
		ours := data.extraInfo == sgliveInputMarker
		follow.pressed[key.virtualKey] = ours
		if !ours {
			follow.otherKeys[key.virtualKey] = true
		} else if key.virtualKey != virtualKeyPacket && !slices.ContainsFunc(follow.keys, isKey) {
			follow.keys = append(follow.keys, key)
		}
	case windowKeyUp, windowSystemKeyUp:
		follow.keys = slices.DeleteFunc(follow.keys, isKey)
		delete(follow.otherKeys, key.virtualKey)
	}
	return callNextHook(code, message, dataPointer)
}

func (follow *inputFollow) mouseHookCallback(code int32, message uintptr, dataPointer unsafe.Pointer) uintptr {
	if code < 0 || dataPointer == nil {
		return callNextHook(code, message, dataPointer)
	}
	switch message {
	case windowLeftButtonDown:
		if (*lowLevelMouseData)(dataPointer).extraInfo == sgliveInputMarker {
			follow.button = true
		} else {
			follow.otherButton = true
		}
	case windowLeftButtonUp:
		follow.button, follow.otherButton = false, false
	}
	return callNextHook(code, message, dataPointer)
}

func setLowLevelHook(kind int, callback uintptr) (uintptr, error) {
	module, _, _ := procGetModuleHandle.Call(0)
	hook, _, callErr := procSetWindowsHookEx.Call(uintptr(kind), callback, module, 0)
	if hook == 0 {
		return 0, fmt.Errorf("SetWindowsHookEx(%d): %w", kind, callErr)
	}
	return hook, nil
}

func callNextHook(code int32, message uintptr, data unsafe.Pointer) uintptr {
	result, _, _ := procCallNextHookEx.Call(0, uintptr(code), message, uintptr(data))
	return result
}

// skipsShortcuts reports whether an event is no press of the user.
func skipsShortcuts(extraInfo uintptr) bool {
	return extraInfo == helperInputMarker || extraInfo == sgliveInputMarker
}
