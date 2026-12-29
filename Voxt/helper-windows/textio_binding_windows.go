//go:build windows

package main

import (
	"fmt"
	"hash/maphash"
	"unsafe"

	"golang.org/x/sys/windows"
)

// Use a process-local seed. In particular, do not put a stable fingerprint
// of a selection (which can be a single word) in the wire protocol.
var bindingSeed = maphash.MakeSeed()

func fieldToken(element *comObject, identity elementIdentity, selection selectionReading) string {
	if !selection.available || identity.isPassword || identity.processID <= 0 {
		return ""
	}
	id, err := runtimeElementID(element)
	if err != nil {
		return ""
	}
	return bindSelection(identity.processID, id, nativeWindow(element), selection)
}

func bindSelection(pid, id int, window uintptr, selection selectionReading) string {
	var h maphash.Hash
	h.SetSeed(bindingSeed)
	fmt.Fprintf(&h, "%d/%d/%d/%d/%d/", pid, id, window, selection.location, selection.length)
	h.Write(selection.digest[:])
	return fmt.Sprintf("%016x", h.Sum64())
}

func stillFocused(automation, original *comObject, identity elementIdentity, token string) bool {
	id, _ := runtimeElementID(original)
	return stillFocusedID(automation, original, identity, token, id)
}

func matchesFocusedID(before, after int, err error) bool {
	// Some providers have no runtime IDs. Only accept that fallback
	// when both readings agree and CompareElements already succeeded.
	return before == after && (before == 0 || err == nil)
}

func stillFocusedID(automation, original *comObject, identity elementIdentity, token string, before int) bool {
	current, err := focusedElement(automation)
	if err != nil {
		return false
	}
	defer current.release()
	same, err := sameElement(automation, original, current)
	if err != nil || !same {
		return false
	}
	active, err := identifyElement(current)
	if err != nil || active.isPassword || active.processID != identity.processID {
		return false
	}
	after, err := runtimeElementID(current)
	if !matchesFocusedID(before, after, err) {
		return false
	}
	return token == "" || fieldToken(current, active, readField(current).selection) == token
}

// WM_PASTE is directed at an identified classic Edit, even if focus moves.
// Do not fall back to Ctrl+V for a task targeting a virtual control.
func pasteDirect(element *comObject, pid int) bool {
	const wmPaste = 0x0302
	window := nativeWindow(element)
	var owner uint32
	if _, err := windows.GetWindowThreadProcessId(windows.HWND(window), &owner); err != nil || int(owner) != pid {
		return false
	}
	var reply uintptr
	sent, _, _ := procSendMessageTimeout.Call(window, wmPaste, 0, 0, smtoAbortIfHung, 500, uintptr(unsafe.Pointer(&reply)))
	return sent != 0
}
