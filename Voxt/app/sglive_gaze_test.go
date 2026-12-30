package main

import (
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive"
)

func TestExperimentalGazeSettings(t *testing.T) {
	old, shipped := gatewayInApp, sgliveShipped
	t.Cleanup(func() { gatewayInApp, sgliveShipped = old, shipped })
	sgliveShipped = func() bool { return true }
	gatewayInApp = func() (sglive.Gateway, bool) { return sglive.Gateway{GazeProgram: "fixture"}, true }
	a, _, tt := newTestApp(t)
	a.navigate("/settings/experiments")
	frames(tt)
	const title = "SG Live gaze assistance"
	if !has(tt, title) || a.settings.Get().Features.SGLive.Gaze {
		t.Fatalf("initial state: %q", firstTexts(tt))
	}
	for _, want := range []bool{true, false} {
		if err := tt.ClickControl(title); err != nil {
			t.Fatal(err)
		}
		frames(tt)
		if got := a.settings.Get().Features.SGLive.Gaze; got != want {
			t.Fatalf("gaze setting = %t, want %t", got, want)
		}
	}
	sgliveShipped = func() bool { return false }
	frames(tt)
	if has(tt, title) {
		t.Fatal("gaze shown without the bundled gateway")
	}
}

func TestSGLiveGazeSwitch(t *testing.T) {
	if os.PathSeparator != '/' {
		t.Skip("Unix companion")
	}
	b := newBarApp(t, "")
	stub := filepath.Join(t.TempDir(), "gaze")
	if err := os.WriteFile(stub, []byte("#!/bin/sh\ntest \"$1\" = --voxt || exit 1\ncat >/dev/null\n"), 0700); err != nil {
		t.Fatal(err)
	}
	old := gatewayInApp
	gatewayInApp = func() (sglive.Gateway, bool) { g, ok := old(); g.GazeProgram = stub; return g, ok }
	for i, want := range []bool{false, true, false} {
		b.openSGLive(false)
		b.phase(sgliveOpen)
		if args := b.gateway.Runs(t)[i].Args; slices.Contains(args, "--gaze") != want {
			t.Fatalf("run %d: %q", i, args)
		}
		b.setSGLiveGaze(!want)
		if b.sgliveNow().Phase != sgliveClosed {
			t.Fatal("gaze change left the bar running")
		}
	}
	b.quit()
	b.noneLeft()
}
