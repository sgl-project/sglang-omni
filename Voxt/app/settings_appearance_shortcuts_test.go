package main

import (
	"fmt"
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
)

func TestInterfaceSizeShortcuts(t *testing.T) {
	a, _, tt := newTestApp(t)
	frames(tt)
	check := func(want float64) {
		t.Helper()
		frames(tt)
		if got, saved := a.prefs.Appearance.Scale, a.settings.Get().Appearance.Scale; got != want || saved != want {
			t.Fatalf("interface size: live %g, saved %g, want %g", got, saved, want)
		}
	}
	tt.Key(0, ui.KeyMinus)
	tt.Key(ui.Cmd|ui.Alt, ui.KeyEqual)
	check(1)
	tt.Key(ui.Cmd, ui.KeyEqual)
	check(1.05)
	// On a US Mac keyboard '+' arrives as the shifted physical '=' key.
	tt.KeyAt(ui.Cmd|ui.Shift, ui.KeyEqual)
	check(1.1)
	a.navigate("/settings/appearance")
	frames(tt)
	const tip = "Changes the interface size for the main window, Transcribe, Translate and Rewrite, and scales meeting text"
	theme, hasTheme := tt.Find("Theme")
	size, hasSize := tt.Find("Global font size")
	accent, hasAccent := tt.Find("Accent colour")
	if !hasTheme || !hasSize || !hasAccent || !(theme.Y < size.Y && size.Y < accent.Y) {
		t.Fatal("Global font size should be between Theme and Accent colour")
	}
	info, ok := tt.Find(tip)
	if !ok || countText(tt, tip) != 1 { // only the info button's accessible label
		t.Fatal("expected the scope on the info button")
	}
	tt.Move(info.X+info.W/2, info.Y+info.H/2)
	frames(tt)
	tt.Advance(time.Second)
	frames(tt)
	if countText(tt, tip) != 2 {
		t.Fatal("hovering did not show the scope of Global font size")
	}
	tt.Move(0, 0)
	frames(tt)
	if countText(tt, tip) != 1 {
		t.Fatal("the scope stayed visible after the pointer left")
	}
	for _, want := range []float64{1.15, 1.2, 1.25, 1.25} {
		tt.Key(ui.Cmd, ui.KeyEqual)
		check(want)
		if !hasExact(tt, fmt.Sprintf("%.0f%%", want*100)) {
			t.Fatalf("Appearance does not show the current size %g", want)
		}
	}
	tt.Key(ui.Cmd, ui.Key0)
	check(1)
	for _, want := range []float64{0.95, 0.9, 0.9} {
		tt.Key(ui.Cmd, ui.KeyMinus)
		check(want)
	}
	clickControl(t, tt, "Global font size")
	tt.Key(0, ui.KeyDown)
	tt.Key(0, ui.KeyEnter)
	check(0.95)
	tt.Key(ui.Cmd, ui.KeyEqual)
	check(1)
}
