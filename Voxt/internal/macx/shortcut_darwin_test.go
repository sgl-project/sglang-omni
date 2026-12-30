//go:build darwin

package macx

import (
	"testing"
	"unsafe"
)

func TestUpstreamKeyboardFilter(t *testing.T) {
	var info eventTapInfo
	if unsafe.Sizeof(info) != 48 || unsafe.Offsetof(info.events) != 16 || unsafe.Offsetof(info.enabled) != 32 {
		t.Fatal("CGEventTapInformation layout changed")
	}
	for _, tc := range []struct {
		tap  eventTapInfo
		want bool
	}{
		{eventTapInfo{enabled: true, events: 1 << 12}, true},
		{eventTapInfo{enabled: true, events: 1 << 10}, true},
		{eventTapInfo{enabled: true, events: 1 << 12, options: 1}, false}, // listen only
		{eventTapInfo{enabled: true, events: 1 << 12, point: 1}, false},   // session
		{eventTapInfo{enabled: true, events: 1 << 12, target: 42}, false}, // one process
		{eventTapInfo{enabled: true, events: 1 << 1}, false},              // mouse
		{eventTapInfo{events: 1 << 12}, false},                            // disabled
	} {
		if tc.tap.upstreamKeyboardFilter() != tc.want {
			t.Errorf("filter %+v: want %t", tc.tap, tc.want)
		}
	}
}
