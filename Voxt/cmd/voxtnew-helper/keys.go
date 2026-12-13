//go:build linux

package main

import (
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

// Linux evdev key codes (from linux/input-event-codes.h).
const (
	evSyn = 0x00
	evKey = 0x01

	keyEsc        = 1
	key1          = 2
	key2          = 3
	key3          = 4
	key4          = 5
	key5          = 6
	key6          = 7
	key7          = 8
	key8          = 9
	key9          = 10
	key0          = 11
	keyMinus      = 12
	keyEqual      = 13
	keyBackspace  = 14
	keyTab        = 15
	keyQ          = 16
	keyW          = 17
	keyE          = 18
	keyR          = 19
	keyT          = 20
	keyY          = 21
	keyU          = 22
	keyI          = 23
	keyO          = 24
	keyP          = 25
	keyLeftBrace  = 26
	keyRightBrace = 27
	keyEnter      = 28
	keyLeftCtrl   = 29
	keyA          = 30
	keyS          = 31
	keyD          = 32
	keyF          = 33
	keyG          = 34
	keyH          = 35
	keyJ          = 36
	keyK          = 37
	keyL          = 38
	keySemicolon  = 39
	keyApostrophe = 40
	keyGrave      = 41
	keyLeftShift  = 42
	keyBackslash  = 43
	keyZ          = 44
	keyX          = 45
	keyC          = 46
	keyV          = 47
	keyB          = 48
	keyN          = 49
	keyM          = 50
	keyComma      = 51
	keyDot        = 52
	keySlash      = 53
	keyRightShift = 54
	keyLeftAlt    = 56
	keySpace      = 57
	keyF1         = 59
	keyF2         = 60
	keyF3         = 61
	keyF4         = 62
	keyF5         = 63
	keyF6         = 64
	keyF7         = 65
	keyF8         = 66
	keyF9         = 67
	keyF10        = 68
	keyF11        = 87
	keyF12        = 88
	keyRightCtrl  = 97
	keyRightAlt   = 100
	keyHome       = 102
	keyUp         = 103
	keyPageUp     = 104
	keyLeft       = 105
	keyRight      = 106
	keyEnd        = 107
	keyDown       = 108
	keyPageDown   = 109
	keyDelete     = 111
	keyLeftMeta   = 125
	keyRightMeta  = 126
	keyF13        = 183
	keyF14        = 184
	keyF15        = 185
	keyF16        = 186
	keyF17        = 187
	keyF18        = 188
	keyF19        = 189
	keyF20        = 190
	keyFn         = 0x1d0

	btnLeft   = 0x110
	btnRight  = 0x111
	btnMiddle = 0x112
	btnSide   = 0x113
	btnExtra  = 0x114
	btnFwd    = 0x115
	btnBack   = 0x116
)

// evdevToKVK maps Linux evdev key codes to macOS kVK_* codes used by Voxt proto.
var evdevToKVK = map[uint16]int{
	keyA: 0, keyS: 1, keyD: 2, keyF: 3, keyH: 4, keyG: 5, keyZ: 6, keyX: 7, keyC: 8, keyV: 9,
	keyB: 11, keyQ: 12, keyW: 13, keyE: 14, keyR: 15, keyY: 16, keyT: 17,
	key1: 18, key2: 19, key3: 20, key4: 21, key6: 22, key5: 23, keyEqual: 24, key9: 25,
	key7: 26, keyMinus: 27, key8: 28, key0: 29, keyRightBrace: 30, keyO: 31, keyU: 32,
	keyLeftBrace: 33, keyI: 34, keyP: 35, keyEnter: 36, keyL: 37, keyJ: 38, keyApostrophe: 39,
	keyK: 40, keySemicolon: 41, keyBackslash: 42, keyComma: 43, keySlash: 44, keyN: 45,
	keyM: 46, keyDot: 47, keyTab: 48, keySpace: 49, keyGrave: 50, keyBackspace: 51, keyEsc: 53,
	keyF17: 64, keyF18: 79, keyF19: 80, keyF20: 90,
	keyF5: 96, keyF6: 97, keyF7: 98, keyF3: 99, keyF8: 100, keyF9: 101,
	keyF11: 103, keyF13: 105, keyF16: 106, keyF14: 107, keyF10: 109, keyF12: 111, keyF15: 113,
	keyHome: 115, keyPageUp: 116, keyDelete: 117, keyF4: 118, keyEnd: 119, keyF2: 120,
	keyPageDown: 121, keyF1: 122, keyLeft: 123, keyRight: 124, keyDown: 125, keyUp: 126,
}

var kvkToEvdev = func() map[int]uint16 {
	m := make(map[int]uint16, len(evdevToKVK))
	for ev, kvk := range evdevToKVK {
		m[kvk] = ev
	}
	return m
}()

var kvkToName = map[int]string{
	0: "A", 1: "S", 2: "D", 3: "F", 4: "H", 5: "G", 6: "Z", 7: "X", 8: "C", 9: "V",
	11: "B", 12: "Q", 13: "W", 14: "E", 15: "R", 16: "Y", 17: "T",
	18: "1", 19: "2", 20: "3", 21: "4", 22: "6", 23: "5", 24: "=", 25: "9",
	26: "7", 27: "-", 28: "8", 29: "0", 30: "]", 31: "O", 32: "U", 33: "[",
	34: "I", 35: "P", 36: "Return", 37: "L", 38: "J", 39: "'", 40: "K", 41: ";",
	42: "\\", 43: ",", 44: "/", 45: "N", 46: "M", 47: ".", 48: "Tab", 49: "Space",
	50: "`", 51: "Delete", 53: "Escape",
	96: "F5", 97: "F6", 98: "F7", 99: "F3", 100: "F8", 101: "F9",
	103: "F11", 109: "F10", 111: "F12", 115: "Home", 116: "PageUp", 117: "ForwardDelete",
	118: "F4", 119: "End", 120: "F2", 121: "PageDown", 122: "F1",
	123: "Left", 124: "Right", 125: "Down", 126: "Up",
}

func evdevModifier(code uint16) (family, side string, ok bool) {
	switch code {
	case keyLeftShift:
		return proto.ModShift, proto.SideLeft, true
	case keyRightShift:
		return proto.ModShift, proto.SideRight, true
	case keyLeftCtrl:
		return proto.ModControl, proto.SideLeft, true
	case keyRightCtrl:
		return proto.ModControl, proto.SideRight, true
	case keyLeftAlt:
		return proto.ModOption, proto.SideLeft, true
	case keyRightAlt:
		return proto.ModOption, proto.SideRight, true
	case keyLeftMeta:
		return proto.ModCommand, proto.SideLeft, true
	case keyRightMeta:
		return proto.ModCommand, proto.SideRight, true
	case keyFn:
		return proto.ModFn, proto.SideAny, true
	}
	return "", "", false
}

func evdevMouseButton(code uint16) (int, bool) {
	switch code {
	case btnMiddle:
		return 2, true
	case btnSide:
		return 3, true
	case btnExtra:
		return 4, true
	case btnFwd:
		return 5, true
	case btnBack:
		return 6, true
	}
	return 0, false
}

func modToEvdev(mod string) uint16 {
	switch strings.ToLower(mod) {
	case proto.ModControl:
		return keyRightCtrl
	case proto.ModShift:
		return keyLeftShift
	case proto.ModOption:
		return keyLeftAlt
	case proto.ModCommand:
		// Map macOS Command in Press combos to logical Ctrl on Linux.
		return keyRightCtrl
	}
	return 0
}
