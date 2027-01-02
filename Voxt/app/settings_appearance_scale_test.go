package main

import (
	"context"
	"fmt"
	"slices"
	"testing"
	"testing/synctest"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func TestInterfaceSizeSteps(t *testing.T) {
	a, _, tt := newTestApp(t)
	frames(tt)
	check := func(want float64) {
		t.Helper()
		frames(tt)
		model := a.appearanceSettingsModel()
		if len(model.ScaleOptions) > 5 || !slices.Contains(model.ScaleValues, 1.0) {
			t.Fatalf("compact presets: %v", model.ScaleOptions)
		}
		if got, saved := a.prefs.Appearance.Scale, a.settings.Get().Appearance.Scale; got != want || saved != want || model.ScaleValues[model.Scale] != want {
			t.Fatalf("size: live %g, saved %g, shown %g, want %g", got, saved, model.ScaleValues[model.Scale], want)
		}
	}
	steps := []float64{0.9, 0.95, 1, 1.05, 1.1, 1.15, 1.2, 1.25}
	if got := a.appearanceSettingsModel().ScaleSteps; !slices.Equal(got, steps) {
		t.Fatalf("steps %v, want %v", got, steps)
	}
	for range 3 {
		a.adjustInterfaceScale(-1)
	}
	check(0.9)
	for _, step := range steps[1:] {
		a.adjustInterfaceScale(1)
		check(step)
	}
	a.adjustInterfaceScale(1)
	check(1.25)
	a.adjustInterfaceScale(0)
	check(1)

	// Deliver the first save's notifications between the second and third presses.
	var queued []func()
	a.postQueue = func(fn func()) { queued = append(queued, fn) }
	a.adjustInterfaceScale(1)
	frames(tt)
	first := queued
	queued = nil
	a.adjustInterfaceScale(1)
	frames(tt)
	for _, notify := range first {
		notify()
	}
	a.adjustInterfaceScale(1)
	frames(tt)
	a.postQueue = nil
	for _, notify := range queued {
		notify()
	}
	check(1.15)

	store := a.settings
	a.settings = lostSave{store, fmt.Errorf("disk full")}
	a.adjustInterfaceScale(-1)
	check(1.15)
	a.settings = store
}

func TestInterfaceSizePicker(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.setInterfaceScale(1.05)
	var queued []func()
	a.postQueue = func(fn func()) { queued = append(queued, fn) }
	selectSize := func(scale float64) {
		t.Helper()
		// The segmented control writes its index before invoking the action.
		a.scale = slices.Index(a.appearanceSettingsModel().ScaleValues, scale)
		a.setInterfaceScale(scale)
	}
	check := func(want float64) {
		t.Helper()
		model := a.appearanceSettingsModel()
		if a.scale != model.Scale || model.ScaleValues[model.Scale] != want {
			t.Errorf("picker index %d, want index %d for %g in %v", a.scale, model.Scale, want, model.ScaleValues)
		}
	}
	selectSize(1.10)
	check(1.10)
	for _, fn := range queued {
		fn()
	}
	a.postQueue = nil
	a.settings = lostSave{a.settings, fmt.Errorf("disk full")}
	selectSize(1.25)
	check(1.10)
}

// Block before the store takes its write lock, so a later save could overtake it.
type heldScaleSave struct {
	settings.Service
	release <-chan struct{}
}

func (s heldScaleSave) Update(ctx context.Context, edit func(*settings.Settings)) error {
	<-s.release
	return s.Service.Update(ctx, edit)
}

func TestInterfaceSizeSaveOrder(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		store := settings.NewMemory()
		release := make(chan struct{})
		a := &app{}
		a.prefs = store.Get()
		a.settings = heldScaleSave{store, release}
		// With no window async runs inline. Start each edit separately and
		// let it reach its first blocking operation before the next edit.
		go a.setInterfaceScale(1.05)
		synctest.Wait()
		a.settings = store
		go a.setInterfaceScale(1.10)
		synctest.Wait()
		if live, saved := a.prefs.Appearance.Scale, store.Get().Appearance.Scale; live != 1.10 || saved != 1 {
			t.Errorf("first save held: live %g, saved %g, want 1.10 and 1", live, saved)
		}
		close(release)
		synctest.Wait()
		if live, saved := a.prefs.Appearance.Scale, store.Get().Appearance.Scale; live != 1.10 || saved != 1.10 {
			t.Errorf("both saves done: live %g, saved %g, want 1.10 for both", live, saved)
		}
	})
}

func TestInterfaceSizeResetOrder(t *testing.T) {
	for _, reset := range []struct {
		name string
		fn   func(*app)
	}{
		{"resetLook", (*app).resetLook},
		{"resetSettings", (*app).resetSettings},
	} {
		t.Run(reset.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				store := settings.NewMemory()
				a := &app{}
				a.prefs = store.Get()
				hold := func(want float64, first func(), later ...func()) {
					t.Helper()
					release := make(chan struct{})
					a.settings = heldScaleSave{store, release}
					go first()
					synctest.Wait()
					a.settings = store
					for _, edit := range later {
						go edit()
						synctest.Wait()
					}
					if got := a.prefs.Appearance.Scale; got != want {
						t.Errorf("live size while blocked %g, want %g", got, want)
					}
					close(release)
					synctest.Wait()
					if live, saved := a.prefs.Appearance.Scale, store.Get().Appearance.Scale; live != want || saved != want {
						t.Errorf("after release: live %g, saved %g, want %g", live, saved, want)
					}
				}
				zoom := func() { a.setInterfaceScale(1.05) }
				restore := func() { reset.fn(a) }
				hold(1, func() { a.setTheme(settings.ThemeDark) }, restore)
				if got, want := store.Get().Appearance.Theme, settings.Defaults().Appearance.Theme; got != want {
					t.Errorf("a delayed theme save undid the reset: saved %q, want %q", got, want)
				}
				hold(1, zoom, restore, func() { a.setTheme(settings.ThemeDark) })
				if got := store.Get().Appearance.Theme; got != settings.ThemeDark {
					t.Errorf("a delayed reset replaced the newer theme with %q", got)
				}
				hold(1.05, restore, zoom)
			})
		})
		t.Run(reset.name+"/lateNotification", func(t *testing.T) {
			a, _, _ := newTestApp(t)
			a.setTheme(settings.ThemeDark)
			var pending []func()
			a.postQueue = func(fn func()) { pending = append(pending, fn) }
			a.setInterfaceScale(1.05)
			a.postQueue = nil
			if len(pending) == 0 || a.settings.Get().Appearance.Scale != 1.05 {
				t.Fatal("expected a committed zoom with its notification held")
			}
			reset.fn(a)
			if a.pendingScaleSaves != 1 || a.settings.Get().Appearance.Scale != 1 {
				t.Fatal("reset did not finish before notification delivery")
			}
			for _, fn := range pending {
				fn()
			}
			live, saved := a.prefs.Appearance, a.settings.Get().Appearance
			if a.pendingScaleSaves != 0 || live.Scale != 1 || saved.Scale != 1 || live.Theme != saved.Theme {
				t.Errorf("after delayed zoom: %d pending, live %g/%s, saved %g/%s", a.pendingScaleSaves, live.Scale, live.Theme, saved.Scale, saved.Theme)
			}
			if err := a.settings.Update(context.Background(), func(s *settings.Settings) { s.Appearance.Scale = 1.1 }); err != nil {
				t.Fatal(err)
			}
			if got := a.prefs.Appearance.Scale; got != 1.1 {
				t.Errorf("a later settings change was ignored: got %g, want 1.1", got)
			}
		})
	}
}
