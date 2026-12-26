//go:build windows

package main

import (
	"reflect"
	"testing"
	"unsafe"
)

const (
	testKeyW           = 0x57
	testKeyC           = 0x43
	testKeyLeft        = 0x25
	testKeyLeftControl = 0xa2
)

// sees passes one event through the hooks of follow, as Windows would.
func (follow *inputFollow) sees(message uintptr, virtualKey uint32, flags uint32, extraInfo uintptr) {
	if message >= windowLeftButtonDown {
		follow.mouseHookCallback(0, message, unsafe.Pointer(&lowLevelMouseData{extraInfo: extraInfo}))
		return
	}
	follow.keyboardHookCallback(0, message, unsafe.Pointer(&lowLevelKeyboardData{virtualKey: virtualKey, scanCode: 17, flags: flags, extraInfo: extraInfo}))
}

func TestHeldInput(t *testing.T) {
	type event struct {
		message    uintptr
		virtualKey uint32
		extraInfo  uintptr
	}
	const agent, user = sgliveInputMarker, 0
	for name, test := range map[string]struct {
		events []event
		keys   []uint16
		button bool
	}{
		"held": {
			[]event{{windowKeyDown, testKeyW, agent}, {windowLeftButtonDown, 0, agent}}, []uint16{testKeyW}, true,
		},
		"released": {
			[]event{{windowKeyDown, testKeyW, agent}, {windowKeyUp, testKeyW, agent}, {windowLeftButtonDown, 0, agent}, {windowLeftButtonUp, 0, agent}}, nil, false,
		},
		"between the halves of a chord": {
			[]event{{windowKeyDown, testKeyLeftControl, agent}, {windowKeyDown, testKeyC, agent}, {windowKeyUp, testKeyC, agent}}, []uint16{testKeyLeftControl}, false,
		},
		"with Alt": {
			[]event{{windowSystemKeyDown, 0xa4, agent}, {windowSystemKeyDown, 0x73, agent}, {windowSystemKeyUp, 0x73, agent}}, []uint16{0xa4}, false,
		},
		"the user's": {
			[]event{{windowKeyDown, testKeyW, user}, {windowLeftButtonDown, 0, user}}, nil, false,
		},
		"the user holds it too": {
			[]event{{windowKeyDown, testKeyW, user}, {windowKeyDown, testKeyW, agent}, {windowLeftButtonDown, 0, agent}, {windowLeftButtonDown, 0, user}}, nil, false,
		},
		"the user let go": {
			[]event{{windowKeyDown, testKeyC, user}, {windowKeyUp, testKeyC, user}, {windowKeyDown, testKeyC, agent}}, []uint16{testKeyC}, false,
		},
		"a character without a key": {
			[]event{{windowKeyDown, virtualKeyPacket, agent}}, nil, false,
		},
	} {
		t.Run(name, func(t *testing.T) {
			follow := &inputFollow{}
			follow.forget()
			for _, event := range test.events {
				follow.sees(event.message, event.virtualKey, 0, event.extraInfo)
			}
			keys, button := follow.release()
			var got []uint16
			for _, key := range keys {
				got = append(got, key.virtualKey)
			}
			if !reflect.DeepEqual(got, test.keys) || button != test.button {
				t.Errorf("releases %#x, button %v; want %#x, %v", got, button, test.keys, test.button)
			}
		})
	}
}

func TestReleaseIsTheSameKey(t *testing.T) {
	follow := &inputFollow{}
	follow.forget()
	follow.sees(windowKeyDown, testKeyLeft, keyboardHookExtended, sgliveInputMarker)
	follow.sees(windowKeyDown, testKeyW, 0, sgliveInputMarker)
	keys, _ := follow.release()
	got := releaseEvents(keys)
	want := []keyboardInput{
		{virtualKey: testKeyW, scanCode: 17, flags: keyEventKeyUp, extraInfo: helperInputMarker},
		{virtualKey: testKeyLeft, scanCode: 17, flags: keyEventKeyUp | keyEventExtendedKey, extraInfo: helperInputMarker},
	}
	if len(got) != 2 || got[0].keyboard != want[0] || got[1].keyboard != want[1] {
		t.Errorf("sends %+v, want %+v", got, want)
	}
	if key, mouse := unsafe.Sizeof(keyboardEvent{}), unsafe.Sizeof(mouseEvent{}); key != mouse {
		t.Errorf("SendInput takes one size for both: %d and %d", key, mouse)
	}
}
