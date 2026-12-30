package main

import (
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

func TestAccessibilityGuide(t *testing.T) {
	bundle := filepath.Join(t.TempDir(), "Voxt 测试 #2.app")
	data, ok := accessibilityDrag(filepath.Join(bundle, "Contents", "Resources"))
	files, err := data.Files()
	if !ok || err != nil || !slices.Equal(files, []string{bundle}) {
		t.Fatalf("dragged %v instead of %s: %v", files, bundle, err)
	}
	for _, path := range []string{"resources", filepath.Join(bundle, "Contents", "MacOS"), filepath.Join(t.TempDir(), "Contents", "Resources")} {
		if _, ok := accessibilityDrag(path); ok {
			t.Errorf("offered an unbundled build at %s", path)
		}
	}

	area := mygo.Rectangle{X: -1440, Y: 30, Width: 1440, Height: 870}
	settings := mygo.Rectangle{X: -1200, Y: 50, Width: 740, Height: 650}
	frame := accessibilityGuideFrame(area, settings)
	if frame.Y < settings.Y+settings.Height || frame.Y+frame.Height > area.Y+area.Height {
		t.Fatalf("guide not below Settings: %v", frame)
	}
	settings.Y += 180
	side := accessibilityGuideFrame(area, settings)
	if side.X < settings.X+settings.Width || side.X+side.Width > area.X+area.Width || side.Y+side.Height > area.Y+area.Height {
		t.Fatalf("guide overlaps Settings or leaves display: %v", side)
	}

	closed, canDrag := false, true
	tt := ui.NewTester(func(c *ui.Context) {
		accessibilityGuideView(c, data, nil, canDrag, func() { closed = true })
	}, frame.Width, frame.Height)
	tt.Move(layout.Pad+40, float32(frame.Height)/2)
	if tt.Cursor() != ui.CursorGrab {
		t.Error("the app icon does not offer a drag")
	}
	for version, want := range map[string]bool{"15.7.1": true, "27.2": true, "27.3": false, "27.3.1": false, "28.0": false, "": false} {
		if accessibilitySupportsDrag(version) != want {
			t.Errorf("wrong drag guidance for macOS %q", version)
		}
	}
	canDrag = false
	frames(tt)
	tt.Move(layout.Pad+41, float32(frame.Height)/2)
	if tt.Cursor() == ui.CursorGrab || !has(tt, "Click + and choose Voxt") || has(tt, "Drag Voxt") {
		t.Fatalf("wrong menu guidance: %q", tt.Texts())
	}
	if err := tt.ClickControl("Close"); err != nil || !closed {
		t.Fatalf("cannot dismiss the guide: %v", err)
	}

	g := &accessibilityGuide{started: time.Now()}
	a := &app{}
	a.accessGuide = g
	a.perms.access = true
	a.syncAccessibilityGuide(&accessibilityGuide{})
	if a.accessGuide != g {
		t.Fatal("a stale check dismissed the new guide")
	}
	a.syncAccessibilityGuide(g)
	if a.accessGuide != nil {
		t.Fatal("guide stays after access is granted")
	}
}
