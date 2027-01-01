//go:build windows

package main

import (
	"errors"
	"slices"
	"testing"
	"time"
	"unsafe"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

func TestMenuMaskEvents(t *testing.T) {
	events := menuMaskEvents()
	if len(events) != 2 {
		t.Fatalf("got %d mask events, want 2", len(events))
	}
	if events[0].kind != inputKeyboard || events[0].keyboard.virtualKey != 0xe8 || events[0].keyboard.flags != 0 || events[0].keyboard.extraInfo != helperInputMarker {
		t.Fatalf("mask key down = %+v", events[0])
	}
	if events[1].kind != inputKeyboard || events[1].keyboard.virtualKey != 0xe8 || events[1].keyboard.flags != keyEventKeyUp || events[1].keyboard.extraInfo != helperInputMarker {
		t.Fatalf("mask key up = %+v", events[1])
	}
}

func TestAltMenuMasking(t *testing.T) {
	t.Run("bare right and left alt taps mask menu on release", func(t *testing.T) {
		bindings := []proto.HotkeyBinding{
			{ID: "right", Modifiers: map[string]string{proto.ModOption: proto.SideRight}, Behavior: proto.BehaviorTap},
			{ID: "left", Modifiers: map[string]string{proto.ModOption: proto.SideLeft}, Behavior: proto.BehaviorTap},
		}
		recognizer := testHotkeyRecognizer(t, bindings, false, nil)
		if down := recognizer.modifier(0xa5, modifierRightOption, 0); down.maskMenu {
			t.Fatalf("right alt down should not mask: %+v", down)
		}
		if up := recognizer.modifier(0xa5, 0, 60); !up.maskMenu || !slices.Equal(firedNames(up.events), []string{"right:trigger"}) {
			t.Fatalf("right alt tap up = %+v", up)
		}
		if down := recognizer.modifier(0xa4, modifierLeftOption, 100); down.maskMenu {
			t.Fatalf("left alt down should not mask: %+v", down)
		}
		if up := recognizer.modifier(0xa4, 0, 160); !up.maskMenu || !slices.Equal(firedNames(up.events), []string{"left:trigger"}) {
			t.Fatalf("left alt tap up = %+v", up)
		}
	})

	t.Run("double-tap masks both taps including first tap without events", func(t *testing.T) {
		bindings := []proto.HotkeyBinding{
			{ID: "tap", Modifiers: map[string]string{proto.ModOption: proto.SideRight}, Behavior: proto.BehaviorTap},
			{ID: "double", Modifiers: map[string]string{proto.ModOption: proto.SideRight}, Behavior: proto.BehaviorDoubleTap},
		}
		recognizer := testHotkeyRecognizer(t, bindings, false, nil)
		recognizer.modifier(0xa5, modifierRightOption, 0)
		first := recognizer.modifier(0xa5, 0, 60)
		if len(first.events) != 0 || !first.maskMenu {
			t.Fatalf("first tap of double-tap should mask even with deferred events: %+v", first)
		}
		recognizer.modifier(0xa5, modifierRightOption, 120)
		second := recognizer.modifier(0xa5, 0, 180)
		if !second.maskMenu || !slices.Equal(firedNames(second.events), []string{"double:trigger"}) {
			t.Fatalf("second tap of double-tap = %+v", second)
		}
		// Unbound Left Alt flushing a pending Right Alt tap must not mask Left Alt.
		recognizer.modifier(0xa5, modifierRightOption, 300)
		if tap1 := recognizer.modifier(0xa5, 0, 350); !tap1.maskMenu {
			t.Fatalf("pending tap should mask: %+v", tap1)
		}
		recognizer.modifier(0xa4, modifierLeftOption, 400)
		unbound := recognizer.modifier(0xa4, 0, 450)
		if unbound.maskMenu || !slices.Equal(firedNames(unbound.events), []string{"tap:trigger"}) {
			t.Fatalf("unbound left alt flushing pending tap = %+v", unbound)
		}
	})

	t.Run("long-press masks on release even after mid-hold configure", func(t *testing.T) {
		returnKey := 36
		finish := proto.HotkeyBinding{ID: "finish", Modifiers: map[string]string{}, Key: &returnKey, Behavior: proto.BehaviorTap}
		hold := proto.HotkeyBinding{ID: "transcribe/0", Modifiers: map[string]string{proto.ModOption: proto.SideRight}, Behavior: proto.BehaviorLongPress}
		recognizer := testHotkeyRecognizer(t, []proto.HotkeyBinding{hold}, false, nil)
		recognizer.modifier(0xa5, modifierRightOption, 0)
		if got := firedNames(recognizer.tick(300)); !slices.Equal(got, []string{"transcribe/0:down"}) {
			t.Fatalf("long press down = %v", got)
		}
		recognizer.configure(testHotkeyRecognizer(t, []proto.HotkeyBinding{finish, hold}, true, nil).config)
		up := recognizer.modifier(0xa5, 0, 800)
		if !up.maskMenu || !slices.Equal(firedNames(up.events), []string{"transcribe/0:up"}) {
			t.Fatalf("long press up after configure = %+v", up)
		}
	})

	t.Run("multi-modifier alt chords mask in both release orders", func(t *testing.T) {
		bindings := []proto.HotkeyBinding{
			{ID: "translate", Modifiers: map[string]string{proto.ModOption: proto.SideRight, proto.ModShift: proto.SideAny}, Behavior: proto.BehaviorTap},
			{ID: "rewriteTap", Modifiers: map[string]string{proto.ModControl: proto.SideAny, proto.ModOption: proto.SideRight}, Behavior: proto.BehaviorTap},
			{ID: "doubleShift", Modifiers: map[string]string{proto.ModOption: proto.SideLeft, proto.ModShift: proto.SideAny}, Behavior: proto.BehaviorDoubleTap},
		}
		recognizer := testHotkeyRecognizer(t, bindings, false, nil)

		// RightOption+Shift tap: Shift released first, Alt last.
		recognizer.modifier(0xa5, modifierRightOption, 0)
		recognizer.modifier(0xa1, modifierRightOption|modifierRightShift, 20)
		if shiftUp := recognizer.modifier(0xa1, modifierRightOption, 40); shiftUp.maskMenu {
			t.Fatalf("shift release should not mask: %+v", shiftUp)
		}
		if altUp := recognizer.modifier(0xa5, 0, 60); !altUp.maskMenu || !slices.Equal(firedNames(altUp.events), []string{"translate:trigger"}) {
			t.Fatalf("right alt last release = %+v", altUp)
		}

		// RightOption+Shift tap: Alt released first, Shift last.
		recognizer.modifier(0xa5, modifierRightOption, 100)
		recognizer.modifier(0xa1, modifierRightOption|modifierRightShift, 120)
		if altUp := recognizer.modifier(0xa5, modifierRightShift, 140); !altUp.maskMenu || len(altUp.events) != 0 {
			t.Fatalf("right alt first release should mask: %+v", altUp)
		}
		if shiftUp := recognizer.modifier(0xa1, 0, 160); shiftUp.maskMenu || !slices.Equal(firedNames(shiftUp.events), []string{"translate:trigger"}) {
			t.Fatalf("shift last release = %+v", shiftUp)
		}

		// Control+RightOption tap in both release orders.
		recognizer.modifier(0xa2, modifierLeftControl, 200)
		recognizer.modifier(0xa5, modifierLeftControl|modifierRightOption, 220)
		if altUp := recognizer.modifier(0xa5, modifierLeftControl, 240); !altUp.maskMenu {
			t.Fatalf("ctrl+rightAlt alt-first release should mask: %+v", altUp)
		}
		if ctrlUp := recognizer.modifier(0xa2, 0, 260); ctrlUp.maskMenu || !slices.Equal(firedNames(ctrlUp.events), []string{"rewriteTap:trigger"}) {
			t.Fatalf("ctrl+rightAlt ctrl-last release = %+v", ctrlUp)
		}
		recognizer.modifier(0xa2, modifierLeftControl, 300)
		recognizer.modifier(0xa5, modifierLeftControl|modifierRightOption, 320)
		if ctrlUp := recognizer.modifier(0xa2, modifierRightOption, 340); ctrlUp.maskMenu {
			t.Fatalf("ctrl+rightAlt ctrl-first release should not mask: %+v", ctrlUp)
		}
		if altUp := recognizer.modifier(0xa5, 0, 360); !altUp.maskMenu || !slices.Equal(firedNames(altUp.events), []string{"rewriteTap:trigger"}) {
			t.Fatalf("ctrl+rightAlt alt-last release = %+v", altUp)
		}

		// LeftOption+Shift double-tap with Alt released first on both taps.
		recognizer.modifier(0xa4, modifierLeftOption, 400)
		recognizer.modifier(0xa0, modifierLeftOption|modifierLeftShift, 410)
		if altUp := recognizer.modifier(0xa4, modifierLeftShift, 430); !altUp.maskMenu {
			t.Fatalf("double-tap first alt release should mask: %+v", altUp)
		}
		if shiftUp := recognizer.modifier(0xa0, 0, 450); shiftUp.maskMenu || len(shiftUp.events) != 0 {
			t.Fatalf("double-tap first shift release = %+v", shiftUp)
		}
		recognizer.modifier(0xa4, modifierLeftOption, 500)
		recognizer.modifier(0xa0, modifierLeftOption|modifierLeftShift, 510)
		if altUp := recognizer.modifier(0xa4, modifierLeftShift, 530); !altUp.maskMenu {
			t.Fatalf("double-tap second alt release should mask: %+v", altUp)
		}
		if shiftUp := recognizer.modifier(0xa0, 0, 550); shiftUp.maskMenu || !slices.Equal(firedNames(shiftUp.events), []string{"doubleShift:trigger"}) {
			t.Fatalf("double-tap second shift release = %+v", shiftUp)
		}
	})

	t.Run("active cancel chord on multi-modifier alt masks in both release orders", func(t *testing.T) {
		cancel := &proto.HotkeyBinding{ID: "cancel", Modifiers: map[string]string{proto.ModOption: proto.SideRight, proto.ModShift: proto.SideAny}, Behavior: proto.BehaviorTap}
		recognizer := testHotkeyRecognizer(t, nil, true, cancel)

		// Alt released first.
		recognizer.modifier(0xa5, modifierRightOption, 0)
		recognizer.modifier(0xa1, modifierRightOption|modifierRightShift, 20)
		if altUp := recognizer.modifier(0xa5, modifierRightShift, 40); !altUp.maskMenu {
			t.Fatalf("cancel alt-first release should mask: %+v", altUp)
		}
		if shiftUp := recognizer.modifier(0xa1, 0, 60); shiftUp.maskMenu || !slices.Equal(firedNames(shiftUp.events), []string{"cancel:trigger"}) {
			t.Fatalf("cancel shift-last release = %+v", shiftUp)
		}

		// Alt released last.
		recognizer.modifier(0xa5, modifierRightOption, 100)
		recognizer.modifier(0xa1, modifierRightOption|modifierRightShift, 120)
		if shiftUp := recognizer.modifier(0xa1, modifierRightOption, 140); shiftUp.maskMenu {
			t.Fatalf("cancel shift-first release should not mask: %+v", shiftUp)
		}
		if altUp := recognizer.modifier(0xa5, 0, 160); !altUp.maskMenu || !slices.Equal(firedNames(altUp.events), []string{"cancel:trigger"}) {
			t.Fatalf("cancel alt-last release = %+v", altUp)
		}
	})

	t.Run("non-alt long-press and spoiled alt long-press do not mask", func(t *testing.T) {
		bindings := []proto.HotkeyBinding{
			{ID: "rightWin", Modifiers: map[string]string{proto.ModCommand: proto.SideRight}, Behavior: proto.BehaviorLongPress},
			{ID: "rightAlt", Modifiers: map[string]string{proto.ModOption: proto.SideRight}, Behavior: proto.BehaviorLongPress},
		}
		recognizer := testHotkeyRecognizer(t, bindings, false, nil)

		// Non-Alt long-press (RightCommand) + unbound Left Alt: Left Alt released first.
		recognizer.modifier(0x5c, modifierRightCommand, 0)
		if got := firedNames(recognizer.tick(300)); !slices.Equal(got, []string{"rightWin:down"}) {
			t.Fatalf("rightWin down = %v", got)
		}
		recognizer.modifier(0xa4, modifierRightCommand|modifierLeftOption, 350)
		if altUp := recognizer.modifier(0xa4, modifierRightCommand, 400); altUp.maskMenu {
			t.Fatalf("unbound Left Alt released during RightCommand long-press must not mask: %+v", altUp)
		}
		if winUp := recognizer.modifier(0x5c, 0, 450); winUp.maskMenu || !slices.Equal(firedNames(winUp.events), []string{"rightWin:up"}) {
			t.Fatalf("rightWin up = %+v", winUp)
		}

		// Non-Alt long-press (RightCommand) + unbound Left Alt: RightCommand released first, Left Alt last.
		recognizer.modifier(0x5c, modifierRightCommand, 600)
		recognizer.tick(900)
		recognizer.modifier(0xa4, modifierRightCommand|modifierLeftOption, 950)
		if winUp := recognizer.modifier(0x5c, modifierLeftOption, 1000); winUp.maskMenu {
			t.Fatalf("rightWin partial release should not mask: %+v", winUp)
		}
		if altUp := recognizer.modifier(0xa4, 0, 1050); altUp.maskMenu || !slices.Equal(firedNames(altUp.events), []string{"rightWin:up"}) {
			t.Fatalf("unbound Left Alt finishing RightCommand long-press must not mask: %+v", altUp)
		}

		// Alt long-press spoiled by unswallowed Tab / F4 / F: keeps PhaseUp, does not mask.
		for index, spoiledKey := range []uint16{0x09, 0x73, 0x46} {
			base := float64(1500 + index*600)
			recognizer.modifier(0xa5, modifierRightOption, base)
			if got := firedNames(recognizer.tick(base + 300)); !slices.Equal(got, []string{"rightAlt:down"}) {
				t.Fatalf("rightAlt down = %v", got)
			}
			if down := recognizer.keyDown(hotkeyPress{virtualKey: spoiledKey}, false, base+350); down.swallow {
				t.Fatalf("spoiled key 0x%x should not swallow", spoiledKey)
			}
			recognizer.keyUp(hotkeyPress{virtualKey: spoiledKey}, base+380)
			if up := recognizer.modifier(0xa5, 0, base+420); up.maskMenu || !slices.Equal(firedNames(up.events), []string{"rightAlt:up"}) {
				t.Fatalf("spoiled long-press Alt+0x%x should emit up without masking: %+v", spoiledKey, up)
			}
		}
		// Right Alt long-press + Shift: releasing Right Alt consumes mask eligibility,
		// so an independent unbound Left Alt tap while Shift stays held must not mask.
		recognizer.modifier(0xa5, modifierRightOption, 3500)
		if got := firedNames(recognizer.tick(3800)); !slices.Equal(got, []string{"rightAlt:down"}) {
			t.Fatalf("rightAlt down = %v", got)
		}
		recognizer.modifier(0xa1, modifierRightOption|modifierRightShift, 3850)
		if rightUp := recognizer.modifier(0xa5, modifierRightShift, 3900); !rightUp.maskMenu {
			t.Fatalf("initial rightAlt release should mask once: %+v", rightUp)
		}
		recognizer.modifier(0xa4, modifierRightShift|modifierLeftOption, 3950)
		if leftUp := recognizer.modifier(0xa4, modifierRightShift, 4000); leftUp.maskMenu {
			t.Fatalf("subsequent unbound Left Alt while Shift held must not mask: %+v", leftUp)
		}
		if shiftUp := recognizer.modifier(0xa1, 0, 4050); shiftUp.maskMenu || !slices.Equal(firedNames(shiftUp.events), []string{"rightAlt:up"}) {
			t.Fatalf("shift release should still emit rightAlt:up without masking: %+v", shiftUp)
		}
	})

	t.Run("swallowed alt key and mouse bindings mask in both release orders across configure", func(t *testing.T) {
		space, button, keyA, tab := 49, 3, 0, 48
		returnKey := 36
		swallowFalse := false
		finish := proto.HotkeyBinding{ID: "finish", Modifiers: map[string]string{}, Key: &returnKey, Behavior: proto.BehaviorTap}
		bindings := []proto.HotkeyBinding{
			{ID: "space", Modifiers: map[string]string{proto.ModOption: proto.SideLeft}, Key: &space, Behavior: proto.BehaviorTap},
			{ID: "mouse", Modifiers: map[string]string{proto.ModOption: proto.SideLeft}, Button: &button, Behavior: proto.BehaviorTap},
			{ID: "passA", Modifiers: map[string]string{proto.ModOption: proto.SideLeft}, Key: &keyA, Behavior: proto.BehaviorTap, Swallow: &swallowFalse},
			{ID: "bareTab", Modifiers: map[string]string{}, Key: &tab, Behavior: proto.BehaviorTap},
		}
		recognizer := testHotkeyRecognizer(t, bindings, false, nil)

		// Swallowed Alt+Space: Alt released first across configure, Space release stays swallowed.
		recognizer.modifier(0xa4, modifierLeftOption, 0)
		if down := recognizer.keyDown(hotkeyPress{virtualKey: 0x20}, false, 30); !down.swallow {
			t.Fatalf("Alt+Space should swallow: %+v", down)
		}
		recognizer.configure(testHotkeyRecognizer(t, append([]proto.HotkeyBinding{finish}, bindings...), true, nil).config)
		if altUp := recognizer.modifier(0xa4, 0, 60); !altUp.maskMenu {
			t.Fatalf("Alt released before swallowed Space should mask: %+v", altUp)
		}
		if keyUp := recognizer.keyUp(hotkeyPress{virtualKey: 0x20}, 90); !keyUp.swallow {
			t.Fatalf("Space release after Alt release should still swallow: %+v", keyUp)
		}

		// Swallowed Alt+Space: Space released first, configure mid-hold, Alt released last.
		recognizer.modifier(0xa4, modifierLeftOption, 120)
		if down := recognizer.keyDown(hotkeyPress{virtualKey: 0x20}, false, 140); !down.swallow {
			t.Fatalf("Alt+Space should swallow: %+v", down)
		}
		if keyUp := recognizer.keyUp(hotkeyPress{virtualKey: 0x20}, 160); !keyUp.swallow {
			t.Fatalf("Space release before Alt should swallow: %+v", keyUp)
		}
		recognizer.configure(testHotkeyRecognizer(t, bindings, false, nil).config)
		if altUp := recognizer.modifier(0xa4, 0, 180); !altUp.maskMenu {
			t.Fatalf("Alt released after Space across configure should mask: %+v", altUp)
		}

		// Swallowed Alt+Mouse4: Alt released first, Mouse4 release stays swallowed.
		recognizer.modifier(0xa4, modifierLeftOption, 200)
		if down := recognizer.keyDown(hotkeyPress{button: button, mouse: true}, false, 230); !down.swallow {
			t.Fatalf("Alt+Mouse4 should swallow: %+v", down)
		}
		if altUp := recognizer.modifier(0xa4, 0, 260); !altUp.maskMenu {
			t.Fatalf("Alt released before swallowed Mouse4 should mask: %+v", altUp)
		}
		if mouseUp := recognizer.keyUp(hotkeyPress{button: button, mouse: true}, 290); !mouseUp.swallow {
			t.Fatalf("Mouse4 release after Alt release should still swallow: %+v", mouseUp)
		}

		// Swallowed Alt+Mouse4: Mouse4 released first, configure mid-hold, Alt released last.
		recognizer.modifier(0xa4, modifierLeftOption, 320)
		if down := recognizer.keyDown(hotkeyPress{button: button, mouse: true}, false, 340); !down.swallow {
			t.Fatalf("Alt+Mouse4 should swallow: %+v", down)
		}
		if mouseUp := recognizer.keyUp(hotkeyPress{button: button, mouse: true}, 360); !mouseUp.swallow {
			t.Fatalf("Mouse4 release before Alt should swallow: %+v", mouseUp)
		}
		recognizer.configure(testHotkeyRecognizer(t, append([]proto.HotkeyBinding{finish}, bindings...), true, nil).config)
		if altUp := recognizer.modifier(0xa4, 0, 380); !altUp.maskMenu {
			t.Fatalf("Alt released after Mouse4 across configure should mask: %+v", altUp)
		}

		// Next unbound Alt tap does not inherit stale swallowedWithAlt.
		recognizer.modifier(0xa4, modifierLeftOption, 400)
		if nextUp := recognizer.modifier(0xa4, 0, 440); nextUp.maskMenu {
			t.Fatalf("swallowedWithAlt leaked to subsequent unbound Alt tap: %+v", nextUp)
		}

		// Unswallowed Swallow=false Alt+A must not mask.
		recognizer.modifier(0xa4, modifierLeftOption, 500)
		if down := recognizer.keyDown(hotkeyPress{virtualKey: 0x41}, false, 530); down.swallow {
			t.Fatalf("Swallow=false Alt+A should not swallow: %+v", down)
		}
		recognizer.keyUp(hotkeyPress{virtualKey: 0x41}, 550)
		if altUp := recognizer.modifier(0xa4, 0, 580); altUp.maskMenu {
			t.Fatalf("Swallow=false Alt+A should not mask: %+v", altUp)
		}

		// Pre-existing swallowed non-Alt key (bare Tab) repeating while unbound Left Alt
		// is held must keep swallowing Tab without arming Alt menu masking.
		if down := recognizer.keyDown(hotkeyPress{virtualKey: 0x09}, false, 600); !down.swallow {
			t.Fatalf("bare Tab should swallow: %+v", down)
		}
		recognizer.modifier(0xa4, modifierLeftOption, 620)
		if rep := recognizer.keyDown(hotkeyPress{virtualKey: 0x09}, true, 640); !rep.swallow {
			t.Fatalf("bare Tab repeat while Alt held should still swallow: %+v", rep)
		}
		if altUp := recognizer.modifier(0xa4, 0, 660); altUp.maskMenu {
			t.Fatalf("repeat of non-Alt swallowed Tab must not arm Alt mask: %+v", altUp)
		}
		if tabUp := recognizer.keyUp(hotkeyPress{virtualKey: 0x09}, 680); !tabUp.swallow {
			t.Fatalf("bare Tab release should still swallow: %+v", tabUp)
		}
	})

	t.Run("spoiled chords unbound alt timed-out holds and non-alt modifiers do not mask", func(t *testing.T) {
		bindings := []proto.HotkeyBinding{
			{ID: "rightAlt", Modifiers: map[string]string{proto.ModOption: proto.SideRight}, Behavior: proto.BehaviorTap},
			{ID: "rightCtrl", Modifiers: map[string]string{proto.ModControl: proto.SideRight}, Behavior: proto.BehaviorTap},
		}
		recognizer := testHotkeyRecognizer(t, bindings, false, nil)
		for _, spoiledKey := range []uint16{0x09, 0x73, 0x46} { // Tab, F4, F
			recognizer.modifier(0xa5, modifierRightOption, 0)
			if down := recognizer.keyDown(hotkeyPress{virtualKey: spoiledKey}, false, 20); down.swallow {
				t.Fatalf("spoiled key 0x%x should not swallow", spoiledKey)
			}
			recognizer.keyUp(hotkeyPress{virtualKey: spoiledKey}, 40)
			if up := recognizer.modifier(0xa5, 0, 60); up.maskMenu || len(up.events) != 0 {
				t.Fatalf("spoiled Alt+0x%x should not mask or fire: %+v", spoiledKey, up)
			}
		}
		// Unbound Left Alt.
		recognizer.modifier(0xa4, modifierLeftOption, 200)
		if up := recognizer.modifier(0xa4, 0, 260); up.maskMenu || len(up.events) != 0 {
			t.Fatalf("unbound Left Alt should not mask: %+v", up)
		}
		// Timed-out hold (> tapMaxMS = 1500ms).
		recognizer.modifier(0xa5, modifierRightOption, 400)
		if up := recognizer.modifier(0xa5, 0, 2000); up.maskMenu || len(up.events) != 0 {
			t.Fatalf("timed-out Right Alt hold should not mask: %+v", up)
		}
		// Non-Alt modifier.
		recognizer.modifier(0xa3, modifierRightControl, 2200)
		if up := recognizer.modifier(0xa3, 0, 2250); up.maskMenu || !slices.Equal(firedNames(up.events), []string{"rightCtrl:trigger"}) {
			t.Fatalf("RightControl tap = %+v", up)
		}
	})
}

func TestKeyboardHookCallbackMenuMask(t *testing.T) {
	newTestManager := func(bindings []proto.HotkeyBinding) (*windowsHotkeys, *[]string, *error) {
		var trace []string
		var maskErr error
		manager := &windowsHotkeys{
			server:            &helperServer{started: time.Now()},
			recognizer:        testHotkeyRecognizer(t, bindings, false, nil),
			registered:        make(map[int]string),
			physicalKeys:      make(map[uint16]bool),
			physicalModifiers: make(map[modifierMask]bool),
			outgoing:          make(chan proto.HotkeyEventParams, 32),
			done:              make(chan struct{}),
		}
		manager.sendMenuMask = func() error {
			trace = append(trace, "mask")
			return maskErr
		}
		manager.nextHook = func(_ int32, _ uintptr, _ unsafe.Pointer) uintptr {
			trace = append(trace, "next")
			return 42
		}
		return manager, &trace, &maskErr
	}

	dispatch := func(manager *windowsHotkeys, msg uintptr, vk uint32, extra uintptr) uintptr {
		data := lowLevelKeyboardData{virtualKey: vk, extraInfo: extra}
		return manager.keyboardHookCallback(0, msg, unsafe.Pointer(&data))
	}

	t.Run("injects mask before callNext on bound Alt up and ignores marked re-entry", func(t *testing.T) {
		bindings := []proto.HotkeyBinding{
			{ID: "right", Modifiers: map[string]string{proto.ModOption: proto.SideRight}, Behavior: proto.BehaviorTap},
		}
		manager, trace, _ := newTestManager(bindings)
		// Initial Alt down + repeated Alt down.
		if ret := dispatch(manager, windowSystemKeyDown, 0xa5, 0); ret != 42 {
			t.Fatalf("alt down ret = %d, want 42", ret)
		}
		if ret := dispatch(manager, windowSystemKeyDown, 0xa5, 0); ret != 42 {
			t.Fatalf("alt repeat down ret = %d, want 42", ret)
		}
		// Marked 0xE8 re-entry events short-circuit straight to callNext.
		for _, event := range menuMaskEvents() {
			msg := uintptr(windowKeyDown)
			if event.keyboard.flags == keyEventKeyUp {
				msg = windowKeyUp
			}
			if ret := dispatch(manager, msg, uint32(event.keyboard.virtualKey), event.keyboard.extraInfo); ret != 42 {
				t.Fatalf("marked re-entry ret = %d, want 42", ret)
			}
		}
		*trace = nil
		if ret := dispatch(manager, windowSystemKeyUp, 0xa5, 0); ret != 42 {
			t.Fatalf("alt up ret = %d, want 42 (must forward Alt release)", ret)
		}
		if !slices.Equal(*trace, []string{"mask", "next"}) {
			t.Fatalf("callback trace = %v, want [mask next]", *trace)
		}
	})

	t.Run("mask error still forwards Alt release without swallowing", func(t *testing.T) {
		bindings := []proto.HotkeyBinding{
			{ID: "right", Modifiers: map[string]string{proto.ModOption: proto.SideRight}, Behavior: proto.BehaviorTap},
		}
		manager, trace, maskErr := newTestManager(bindings)
		*maskErr = errors.New("SendInput blocked by UIPI")
		dispatch(manager, windowSystemKeyDown, 0xa5, 0)
		*trace = nil
		if ret := dispatch(manager, windowSystemKeyUp, 0xa5, 0); ret != 42 {
			t.Fatalf("alt up on mask error ret = %d, want 42", ret)
		}
		if !slices.Equal(*trace, []string{"mask", "next"}) {
			t.Fatalf("callback trace on mask error = %v, want [mask next]", *trace)
		}
		if manager.menuMaskErrors != 1 {
			t.Fatalf("menuMaskErrors = %d, want 1", manager.menuMaskErrors)
		}
	})

	t.Run("registeredMatch during active Alt long-press keeps PhaseUp without masking", func(t *testing.T) {
		keyA := 0
		swallowFalse := false
		bindings := []proto.HotkeyBinding{
			{ID: "rightHold", Modifiers: map[string]string{proto.ModOption: proto.SideRight}, Behavior: proto.BehaviorLongPress},
			{ID: "regA", Modifiers: map[string]string{proto.ModOption: proto.SideAny}, Key: &keyA, Behavior: proto.BehaviorTap, Swallow: &swallowFalse},
		}
		manager, trace, _ := newTestManager(bindings)
		if !eligibleForRegisteredHotkey(&manager.recognizer.config.bindings[1]) {
			t.Fatal("regA binding must satisfy eligibleForRegisteredHotkey")
		}
		manager.registered[1] = "regA"
		dispatch(manager, windowSystemKeyDown, 0xa5, 0)
		// Advance past longPressMS (300 ms) so longFired is active before regA hits.
		if got := firedNames(manager.recognizer.tick(manager.nowMS() + 400)); !slices.Equal(got, []string{"rightHold:down"}) {
			t.Fatalf("rightHold down = %v", got)
		}
		dispatch(manager, windowSystemKeyDown, 0x41, 0)
		dispatch(manager, windowKeyUp, 0x41, 0)
		*trace = nil
		dispatch(manager, windowSystemKeyUp, 0xa5, 0)
		if !slices.Equal(*trace, []string{"next"}) {
			t.Fatalf("registeredMatch Alt up trace = %v, want [next]", *trace)
		}
		select {
		case event := <-manager.outgoing:
			if event.Binding != "rightHold" || event.Phase != proto.PhaseUp {
				t.Fatalf("unexpected outgoing event: %+v", event)
			}
		default:
			t.Fatal("expected rightHold PhaseUp after registeredMatch")
		}
	})

	t.Run("finishRecording clears Alt mask state without dropping active key long-press PhaseUp", func(t *testing.T) {
		space, keyF8 := 49, 100
		bindings := []proto.HotkeyBinding{
			{ID: "space", Modifiers: map[string]string{proto.ModOption: proto.SideLeft}, Key: &space, Behavior: proto.BehaviorTap},
			{ID: "holdF8", Modifiers: map[string]string{}, Key: &keyF8, Behavior: proto.BehaviorLongPress},
		}
		manager, trace, _ := newTestManager(bindings)
		// Start an active key long-press (F8) and also arm swallowedWithAlt via Alt+Space.
		if ret := dispatch(manager, windowKeyDown, 0x77, 0); ret != 1 {
			t.Fatalf("F8 long-press down ret = %d, want 1", ret)
		}
		select {
		case event := <-manager.outgoing:
			if event.Binding != "holdF8" || event.Phase != proto.PhaseDown {
				t.Fatalf("unexpected down event: %+v", event)
			}
		default:
			t.Fatal("expected holdF8 PhaseDown")
		}
		dispatch(manager, windowSystemKeyDown, 0xa4, 0)
		if ret := dispatch(manager, windowSystemKeyDown, 0x20, 0); ret != 1 {
			t.Fatalf("swallowed Alt+Space down ret = %d, want 1", ret)
		}
		select {
		case event := <-manager.outgoing:
			if event.Binding != "space" || event.Phase != proto.PhaseTrigger {
				t.Fatalf("unexpected space event: %+v", event)
			}
		default:
			t.Fatal("expected space trigger")
		}
		// Enter and finish shortcut recording before Alt or F8 releases.
		manager.recording = &windowsHotkeyRecording{done: make(chan hotkeyRecordOutcome, 1)}
		manager.finishRecording(hotkeyRecordOutcome{keys: "F9"})
		// Releasing the already-active F8 long-press must still emit PhaseUp and swallow key-up.
		if ret := dispatch(manager, windowKeyUp, 0x77, 0); ret != 1 {
			t.Fatalf("F8 long-press up after recording ret = %d, want 1", ret)
		}
		select {
		case event := <-manager.outgoing:
			if event.Binding != "holdF8" || event.Phase != proto.PhaseUp {
				t.Fatalf("unexpected up event after recording: %+v", event)
			}
		default:
			t.Fatal("expected holdF8 PhaseUp to be preserved across finishRecording")
		}
		// Subsequent unbound Left Alt tap must not inherit stale swallowedWithAlt.
		dispatch(manager, windowSystemKeyDown, 0xa4, 0)
		*trace = nil
		dispatch(manager, windowSystemKeyUp, 0xa4, 0)
		if !slices.Equal(*trace, []string{"next"}) {
			t.Fatalf("post-recording unbound Alt up trace = %v, want [next]", *trace)
		}
	})
}
