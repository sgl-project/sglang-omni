package main

import "testing"

// TestKeepOnTop: Window → Keep on Top is kept, and a second press ends it.
func TestKeepOnTop(t *testing.T) {
	a, _, _ := newTestApp(t)
	for _, want := range []bool{true, false} {
		a.toggleKeepOnTop()
		if got := a.prefs.General.KeepOnTop; got != want {
			t.Errorf("keep on top %v, want %v", got, want)
		}
	}
}
