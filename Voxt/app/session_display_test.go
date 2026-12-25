package main

import (
	"strings"
	"testing"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/macx"
)

func TestOverlayDisplayPrefersFocusedWindow(t *testing.T) {
	displayA := mygo.Display{ID: 1, Label: "A", WorkArea: mygo.Rectangle{X: 0, Y: 0, Width: 1440, Height: 900}}
	displayB := mygo.Display{ID: 2, Label: "B", WorkArea: mygo.Rectangle{X: 1440, Y: 0, Width: 1440, Height: 900}}
	oldFrame, oldMatching, oldPointer := overlayFocusedWindowFrame, overlayDisplayMatching, overlayPointerDisplay
	t.Cleanup(func() {
		overlayFocusedWindowFrame, overlayDisplayMatching, overlayPointerDisplay = oldFrame, oldMatching, oldPointer
	})
	overlayPointerDisplay = func() mygo.Display { return displayA }
	overlayDisplayMatching = func(mygo.Rectangle) mygo.Display { return displayB }

	for _, tc := range []struct {
		name       string
		frame      macx.WindowFrame
		focused    bool
		want       mygo.Rectangle
		wantSource string
	}{
		{name: "focus on B with pointer on A", frame: macx.WindowFrame{X: 1500, Y: 100, Width: 1000, Height: 700}, focused: true, want: displayB.WorkArea, wantSource: "focused window"},
		{name: "no focused window falls back to the pointer", want: displayA.WorkArea, wantSource: "pointer"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			overlayFocusedWindowFrame = func() (macx.WindowFrame, bool) { return tc.frame, tc.focused }
			a := &app{}
			a.ov.native = true
			got, source := a.overlayDisplay()
			if got != tc.want {
				t.Errorf("display work area = %v, want %v", got, tc.want)
			}
			if !strings.Contains(source, tc.wantSource) {
				t.Errorf("display description = %q, want source %q", source, tc.wantSource)
			}
		})
	}
}
