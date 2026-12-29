//go:build darwin

package macx

import "github.com/ebitengine/purego/objc"

// One shortcut dialog at a time. AppKit installs, calls and removes its
// local monitor on the main thread.
var stopShortcutWindow func()

// WatchShortcutWindow reports physical key codes and raw modifier flags
// delivered to the current key window. A modifier change has code -1.
// Start and stop on the main thread.
func WatchShortcutWindow(report func(code int, flags uint64)) func() {
	if report == nil || load() != nil || !objc.Send[bool](class("NSThread"), objc.RegisterName("isMainThread")) {
		return func() {}
	}
	if stopShortcutWindow != nil {
		stopShortcutWindow()
	}
	app := class("NSApplication").Send(selSharedApp)
	keyWindow := objc.RegisterName("keyWindow")
	window := app.Send(keyWindow)
	if window == 0 || !objc.Send[bool](app, selIsActive) {
		return func() {}
	}

	const keyDown, flagsChanged = 10, 12
	eventWindow := objc.RegisterName("window")
	eventType := objc.RegisterName("type")
	isRepeat := objc.RegisterName("isARepeat")
	keyCode := objc.RegisterName("keyCode")
	flags := objc.RegisterName("modifierFlags")
	block := objc.NewBlock(func(_ objc.Block, event objc.ID) objc.ID {
		if report == nil || !objc.Send[bool](app, selIsActive) || app.Send(keyWindow) != window {
			return event
		}
		if target := event.Send(eventWindow); target != 0 && target != window {
			return event
		}
		code := -1
		if objc.Send[uint](event, eventType) == keyDown {
			if objc.Send[bool](event, isRepeat) {
				return event
			}
			code = int(objc.Send[uint16](event, keyCode))
		}
		report(code, objc.Send[uint64](event, flags))
		return event
	})
	defer block.Release()
	events := class("NSEvent")
	add := objc.RegisterName("addLocalMonitorForEventsMatchingMask:handler:")
	token := events.Send(add, uintptr(1<<keyDown|1<<flagsChanged), uintptr(block))
	if token == 0 {
		return func() {}
	}
	token.Send(objc.RegisterName("retain"))
	stopShortcutWindow = func() {
		if report == nil {
			return
		}
		report = nil
		stopShortcutWindow = nil
		events.Send(objc.RegisterName("removeMonitor:"), token)
		token.Send(objc.RegisterName("release"))
	}
	return stopShortcutWindow
}
