package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"slices"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/permission"
)

func TestPermissionsAccessibilityRevoked(t *testing.T) {
	for _, entry := range []string{"setup", "settings"} {
		t.Run(entry, func(t *testing.T) {
			a, fs, _ := newTestApp(t)
			fs.handlers[proto.MethodPermissionsStatus] = func(json.RawMessage) (any, error) {
				return proto.PermissionsResult{Accessibility: true}, nil // stale after revocation
			}
			granted := true
			var probeErr error
			a.accessWatch.probe = func() (bool, error) { return granted, probeErr }
			var tick func()
			a.laterHook = func(d time.Duration, fn func()) {
				if d == accessibilityInterval {
					if tick != nil {
						t.Fatal("duplicate permission timer")
					}
					tick = fn
				}
			}
			advance := func() {
				t.Helper()
				if tick == nil {
					t.Fatal("permissions stopped refreshing")
				}
				fn := tick
				tick = nil
				fn()
			}
			if entry == "setup" {
				a.openOnboarding()
				a.obGo(obPermissions)
			} else {
				a.navigate("/settings/permissions")
			}
			check := func(want bool) {
				t.Helper()
				row := a.permissionsModel().Accessibility
				if row.Allowed != want || row.Open == want {
					t.Fatalf("settings: %+v, want allowed %t", row, want)
				}
				if entry == "setup" {
					access := a.onboardingViewState().Permissions.Access
					if access.OK != want || access.CanAsk == want || access.CanOpen == want {
						t.Fatalf("onboarding: %+v, want allowed %t", access, want)
					}
				}
			}
			check(true)
			granted, probeErr = false, errors.New("probe timed out")
			advance()
			check(true)
			probeErr = nil
			advance()
			check(false)
			a.recheckPermissions()
			check(false)
			granted = true
			advance()
			check(true)
			if entry == "setup" {
				a.obGo(obWelcome)
			} else {
				a.navigate("/settings/general")
			}
			advance()
			if tick != nil {
				t.Fatal("permission timer survived leaving the page")
			}
		})
	}
}

func TestPermissionsAccessibilityPendingCheck(t *testing.T) {
	a := &app{}
	var pending []func()
	a.postQueue = func(fn func()) { pending = append(pending, fn) }
	finish := func() {
		t.Helper()
		if len(pending) != 1 {
			t.Fatalf("expected one outstanding check, got %d", len(pending))
		}
		fn := pending[0]
		pending = nil
		fn()
	}
	a.accessWatch.probe = func() (bool, error) { return true, nil }
	a.reportAccessibility(true)
	a.verifyAccessibility()
	a.verifyAccessibility()
	a.reportAccessibility(false)
	finish()
	if a.perms.access || a.accessWatch.checking {
		t.Fatal("late success overrode a newer denial or blocked the next check")
	}
	a.accessWatch.probe = func() (bool, error) { return false, nil }
	a.reportAccessibility(true)
	a.verifyAccessibility()
	a.reportAccessibility(false)
	a.reportAccessibility(true)
	finish()
	if !a.perms.access || a.accessWatch.revoked {
		t.Fatal("late denial overrode a new grant")
	}
	a.verifyAccessibility()
	a.reportAccessibility(true)
	finish()
	if a.perms.access || !a.accessWatch.revoked {
		t.Fatal("repeated grant report masked a fresh denial")
	}
	// Outside the permission pages there is no timer to verify a new grant.
	a.reportAccessibility(true)
	a.reportAccessibility(false)
	a.accessWatch.probe = func() (bool, error) { return true, nil }
	a.reportAccessibility(true)
	finish()
	if a.perms.access {
		t.Fatal("accepted a new grant before checking it")
	}
	finish()
	if !a.perms.access || a.accessWatch.revoked {
		t.Fatal("lost the grant reported during the previous check")
	}
	a.quitting = true
	a.reportAccessibility(true)
	a.verifyAccessibility()
	if len(pending) != 0 {
		t.Fatal("started another check while quitting")
	}
}

// TestRecheckFirstReadShowsOwn: before anything was read, a recheck shows
// this process's read until the helper answers, not empty rows; the
// helper's answer then replaces it.
func TestRecheckFirstReadShowsOwn(t *testing.T) {
	a, _, tt := newTestApp(t)
	frames(tt)
	a.perms.mic, a.perms.speech, a.perms.access, a.perms.checked = permission.Unknown, permission.Unknown, false, false
	var queued []func()
	a.postQueue = func(fn func()) { queued = append(queued, fn) }
	a.recheckPermissions()
	if !a.perms.checked || a.perms.mic != permission.Granted || len(queued) == 0 {
		t.Errorf("before the helper answers: checked %v, microphone %v, %d posts", a.perms.checked, a.perms.mic, len(queued))
	}
	for _, fn := range queued {
		fn()
	}
	a.postQueue = nil
	if a.perms.mic != permission.NotDetermined {
		t.Errorf("after the helper answered: microphone %v", a.perms.mic)
	}
}

// TestAudioRefreshStaysEnabled: reading the microphones (each time the
// section opens) does not grey out Refresh for a frame.
func TestAudioRefreshStaysEnabled(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.navigate("/settings/audio")
	frames(tt)
	idle := slices.Clone(tt.Image().Pix)
	var queued []func()
	a.postQueue = func(fn func()) { queued = append(queued, fn) }
	a.loadDevices()
	frames(tt)
	if !a.audio.loading || !bytes.Equal(idle, tt.Image().Pix) {
		t.Errorf("the section changed while reading the microphones (loading %v)", a.audio.loading)
	}
	for _, fn := range queued {
		fn()
	}
	a.postQueue = nil
}

// TestSelfCheckReadsPermissionsNow: Run check reports the permissions as
// the helper reads them now, not as they were last read.
func TestSelfCheckReadsPermissionsNow(t *testing.T) {
	a, fs, tt := newTestApp(t)
	frames(tt)
	if a.perms.mic != permission.NotDetermined {
		t.Fatalf("microphone %v before", a.perms.mic)
	}
	fs.mu.Lock()
	fs.handlers[proto.MethodPermissionsStatus] = func(json.RawMessage) (any, error) {
		return proto.PermissionsResult{Microphone: proto.PermGranted, SpeechRecognition: proto.PermGranted}, nil
	}
	fs.mu.Unlock()
	var queued []func() // the helper answers later, as it does in the app
	a.postQueue = func(fn func()) { queued = append(queued, fn) }
	a.runSelfCheck()
	for len(queued) > 0 {
		fn := queued[0]
		queued = queued[1:]
		fn()
	}
	a.postQueue = nil
	for _, check := range a.checks {
		if check.id == "microphone" && check.status != "pass" {
			t.Errorf("microphone check %q: %s", check.status, check.detail)
		}
	}
	if len(a.checks) == 0 || a.selfChecking {
		t.Errorf("checks %d, still checking %v", len(a.checks), a.selfChecking)
	}
}
