//go:build darwin

package macx

import (
	"os"
	"slices"
	"strings"

	"github.com/ebitengine/purego"
)

// CGEventTapInformation in CoreGraphics/CGEventTypes.h (64-bit macOS).
type tapInfo struct {
	id, point, options                 uint32
	events                             uint64
	pid, target                        int32
	enabled                            bool
	minLatency, avgLatency, maxLatency float32
}

type tapList func(uint32, *tapInfo, *uint32) int32

// ShortcutListeners lists other apps that could filter this class of input.
// Quartz doesn't report individual shortcuts or whether an event was dropped.
// This only reads tap metadata, never installs a tap or requests access.
func ShortcutListeners(modifiersOnly bool) []string {
	if load() != nil {
		return nil
	}
	symbol, err := purego.Dlsym(purego.RTLD_DEFAULT, "CGGetEventTapList")
	if err != nil {
		return nil
	}
	var list tapList
	purego.RegisterFunc(&list, symbol)
	var names []string
	pooled(func() {
		running := class("NSRunningApplication")
		names = shortcutListeners(modifiersOnly, list, func(pid int32) App {
			app := running.Send(selRunningApp, pid)
			if app == 0 {
				return App{}
			}
			return App{BundleID: goString(app.Send(selBundleID)), Name: goString(app.Send(selName))}
		})
	})
	return names
}

func shortcutListeners(modifiersOnly bool, list tapList, owner func(int32) App) []string {
	var count uint32
	if list(0, nil, &count) != 0 || count == 0 {
		return nil
	}
	taps := make([]tapInfo, count)
	if list(count, &taps[0], &count) != 0 || count > uint32(len(taps)) {
		return nil // a new tap appeared between the count and the read
	}

	const (
		keyDown      = 1 << 10
		flagsChanged = 1 << 12
		sessionTap   = 1
		defaultTap   = 0
	)
	mask := uint64(keyDown)
	if modifiersOnly {
		mask = flagsChanged
	}
	pid := int32(os.Getpid())
	self := strings.ToLower(owner(pid).BundleID)
	var names []string
	for _, tap := range taps[:count] {
		// HID precedes Voxt's session tap. Order within a level is unknown.
		if !tap.enabled || tap.options != defaultTap || tap.point > sessionTap || tap.target != 0 || tap.events&mask == 0 {
			continue
		}
		if tap.pid <= 0 || tap.pid == pid {
			continue
		}
		app := owner(tap.pid)
		id := strings.ToLower(strings.TrimSpace(app.BundleID))
		name := strings.TrimSpace(app.Name)
		if id == "" || name == "" || strings.HasPrefix(id, "com.apple.") || id == self || self != "" && strings.HasPrefix(id, self+".") {
			continue
		}
		names = append(names, name)
	}
	slices.Sort(names)
	return slices.Compact(names)
}
