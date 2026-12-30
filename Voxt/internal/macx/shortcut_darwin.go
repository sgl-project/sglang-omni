//go:build darwin

package macx

import (
	"slices"
	"strings"

	"github.com/ebitengine/purego"
)

// CGEventTapInformation in CoreGraphics/CGEventTypes.h.
type eventTapInfo struct {
	id, point, options uint32
	events             uint64
	pid, target        int32
	enabled            bool
	latency            [3]float32
}

// The recorder starts at the head of the session. Consider only active,
// global filters at the earlier HID stage, where the order is unambiguous.
// The mask tells us the event types, never which shortcut an app handles.
func (t eventTapInfo) upstreamKeyboardFilter() bool {
	const hid, active, keyboard = 0, 0, 1<<10 | 1<<12 // keyDown, flagsChanged
	return t.enabled && t.point == hid && t.options == active && t.target == 0 && t.events&keyboard != 0
}

// ShortcutFilters reads metadata only. It does not install an event tap.
func ShortcutFilters() []string {
	if load() != nil {
		return nil
	}
	addr, err := purego.Dlsym(purego.RTLD_DEFAULT, "CGGetEventTapList")
	if err != nil {
		return nil
	}
	var list func(uint32, *eventTapInfo, *uint32) int32
	purego.RegisterFunc(&list, addr)
	var n uint32
	if list(0, nil, &n) != 0 || n == 0 {
		return nil
	}
	taps := make([]eventTapInfo, n)
	if list(n, &taps[0], &n) != 0 || n > uint32(len(taps)) {
		return nil
	}

	var names []string
	pooled(func() {
		running := class("NSRunningApplication")
		for _, tap := range taps[:n] {
			if !tap.upstreamKeyboardFilter() || tap.pid <= 0 {
				continue
			}
			app := running.Send(selRunningApp, tap.pid)
			if app == 0 {
				continue
			}
			id := goString(app.Send(selBundleID))
			if id == "" || strings.HasPrefix(id, "com.apple.") {
				continue
			}
			if name := strings.TrimSpace(goString(app.Send(selName))); name != "" && !slices.Contains(names, name) {
				names = append(names, name)
			}
		}
	})
	return names
}
