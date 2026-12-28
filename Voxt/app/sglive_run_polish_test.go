package main

import (
	"slices"
	"testing"
)

// TestSGLivePolish: off until the user turns it on. A gateway then asks for a request
// to be polished, and gets it from the model for text clean-up.
func TestSGLivePolish(t *testing.T) {
	b := newBarApp(t, "")
	for i, want := range []bool{false, true, false} {
		b.openSGLive(false)
		b.phase(sgliveOpen)
		if args := b.gateway.Runs(t)[i].Args; slices.Contains(args, "--polish-requests") != want {
			t.Fatalf("run %d: arguments %q", i, args)
		}
		if state := b.sgliveSettingsModel(); state.Polish != want || state.PolishProblem != "" {
			t.Fatalf("run %d: the settings say %+v", i, state)
		}
		if b.setSGLivePolish(!want); b.settings.Get().Features.SGLive.Polish == want {
			t.Fatal("the switch is not saved")
		}
		if b.sgliveNow().Phase != sgliveClosed {
			t.Fatalf("run %d goes on after the switch", i)
		}
	}
	b.quit()
	b.noneLeft()
}
