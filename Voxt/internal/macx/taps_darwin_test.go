//go:build darwin

package macx

import (
	"os"
	"slices"
	"testing"
	"unsafe"
)

func TestTapInfoLayout(t *testing.T) {
	var tap tapInfo
	if unsafe.Sizeof(tap) != 48 || unsafe.Offsetof(tap.events) != 16 || unsafe.Offsetof(tap.pid) != 24 || unsafe.Offsetof(tap.enabled) != 32 {
		t.Fatal("tapInfo doesn't match CGEventTapInformation")
	}
}

func TestShortcutListeners(t *testing.T) {
	const flags, key = 1 << 12, 1 << 10
	self := int32(os.Getpid())
	owner := func(pid int32) App {
		switch pid {
		case self, self + 1:
			return App{BundleID: "local.voxt", Name: "Voxt"}
		case self + 2:
			return App{BundleID: "com.apple.siri", Name: "Siri"}
		case self + 3:
			return App{Name: "Unknown"}
		case self + 4:
			return App{BundleID: "local.voxt.helper", Name: "Helper"}
		case self + 5:
			return App{BundleID: "example.input", Name: "Input"}
		case self + 6:
			return App{BundleID: "example.keyboard", Name: "Keyboard"}
		default:
			return App{BundleID: "example.other", Name: "Other"}
		}
	}
	taps := []tapInfo{
		{enabled: true, events: flags, pid: self + 5},
		{enabled: true, events: flags, pid: self + 5, point: 1},
		{enabled: true, events: key, pid: self + 6, point: 1},
		{enabled: true, events: flags, pid: self + 7, point: 2},
		{enabled: true, events: flags, pid: self + 7, target: 1},
		{enabled: true, events: flags, pid: self + 7, options: 1},
		{enabled: true, events: 1 << 1, pid: self + 7},
		{events: flags, pid: self + 7},
	}
	for pid := self; pid <= self+4; pid++ {
		taps = append(taps, tapInfo{enabled: true, events: flags, pid: pid})
	}
	read := func(n uint32, dst *tapInfo, count *uint32) int32 {
		*count = uint32(len(taps))
		if dst != nil {
			copy(unsafe.Slice(dst, n), taps)
		}
		return 0
	}
	for modifiersOnly, want := range map[bool]string{true: "Input", false: "Keyboard"} {
		if got := shortcutListeners(modifiersOnly, read, owner); !slices.Equal(got, []string{want}) {
			t.Errorf("modifiersOnly=%v: got %q, want %q", modifiersOnly, got, want)
		}
	}
}

func TestShortcutListenersUnavailable(t *testing.T) {
	for _, failure := range []string{"count", "read", "empty", "grew"} {
		read := func(n uint32, dst *tapInfo, count *uint32) int32 {
			if failure == "count" || n > 0 && failure == "read" {
				return -1
			}
			if failure != "empty" {
				*count = n + 1
			}
			return 0
		}
		if got := shortcutListeners(true, read, nil); got != nil {
			t.Errorf("%s: got %q", failure, got)
		}
	}
}
