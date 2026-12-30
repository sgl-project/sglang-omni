package main

import (
	"context"
	"runtime"
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestTopBarWayBack: the sidebar's pages have no way back in the top bar; a page opened from another names it.
func TestTopBarWayBack(t *testing.T) {
	a, _, tt := newTestApp(t)
	tt.SetSize(windowWidth, 480)
	now := time.Now()
	for _, id := range []string{"m1", "m2"} {
		if _, err := a.lib.store.Meetings().CreateMeeting(context.Background(), store.Meeting{ID: id, Title: "Sync " + id, Status: store.MeetingDone, Mode: store.MeetingModeMeeting, CreatedAt: now, EndedAt: now}); err != nil {
			t.Fatal(err)
		}
	}
	none := func(where string) {
		t.Helper()
		frames(tt)
		if has(tt, "Forward") {
			t.Errorf("%s: a Forward button", where)
		}
		if title, back := a.headerBack(); back != nil {
			t.Errorf("%s: a way back to %s", where, title)
		}
	}
	back := func(title, want string) {
		t.Helper()
		frames(tt)
		clickControl(t, tt, "Back to "+title)
		frames(tt)
		if got := a.shownPath(); got != want {
			t.Fatalf("back to %s went to %s, want %s", title, got, want)
		}
	}
	for _, path := range []string{"/history", "/notes", "/meetings", "/dictionary", "/snippets", "/home"} {
		a.navigate(path)
		none(path)
	}

	homeY := func() float32 {
		t.Helper()
		r, ok := tt.Find("Models")
		if !ok {
			t.Fatal("no Models on Home")
		}
		return r.Y
	}
	top := homeY()
	tt.Scroll(600, 300, 0, 120)
	frames(tt)
	at := homeY()
	if at == top {
		t.Fatal("Home did not scroll")
	}
	a.navigate("/settings/models")
	none("settings from Home")
	clickControl(t, tt, "Back to Settings")
	frames(tt)
	if got := a.shownPath(); got != settingsPath {
		t.Fatalf("Settings Back went to %s, want the directory", got)
	}
	a.router.Back()
	a.syncPage()
	frames(tt)
	if got := a.shownPath(); got != "/home" {
		t.Fatalf("router Back went to %s, want /home", got)
	}
	if homeY() != at {
		t.Errorf("Home came back at %v from Settings, was at %v", homeY(), at)
	}
	a.openMeetingDetail("m1")
	back("Home", "/home")
	if homeY() != at {
		t.Errorf("Home came back at %v from a meeting, was at %v", homeY(), at)
	}
	if a.mv.detail != nil {
		t.Error("the meeting is still open")
	}

	// Settings' directory is a top-level page, with no dialog close control.
	tt.Key(ui.Cmd, ui.KeyComma)
	none("settings")
	if a.shownPath() != settingsPath || a.settingsOpen {
		t.Fatalf("Settings directory: %q, open %v", a.shownPath(), a.settingsOpen)
	}

	a.navigate("/meetings")
	a.openMeetingDetail("m2")
	back("Meetings", "/meetings")
	none("/meetings")
	// The keys go both ways, and read the meeting again.
	mods, backKey, forwardKey := ui.Alt, ui.KeyLeft, ui.KeyRight
	if runtime.GOOS == "darwin" {
		mods, backKey, forwardKey = ui.Cmd, ui.KeyBracketLeft, ui.KeyBracketRight
	}
	tt.Key(mods, forwardKey)
	frames(tt)
	if a.router.Path() != "/meetings/m2" || a.mv.detail == nil || a.mv.detail.id != "m2" {
		t.Fatalf("forward: %s, %+v", a.router.Path(), a.mv.detail)
	}
	tt.Key(mods, backKey)
	frames(tt)
	if a.router.Path() != "/meetings" || a.mv.detail != nil {
		t.Fatalf("back: %s, %+v", a.router.Path(), a.mv.detail)
	}
	a.navigate("/logs")
	back("Meetings", "/meetings")
}
