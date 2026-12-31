package main

import (
	"context"
	"slices"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func (a *app) appearanceSettingsModel() settingsAppearanceViewState {
	return buildSettingsAppearanceViewState(i18n.CurrentTranslator(), a.prefs.Appearance, a.prefs.Features)
}

func (a *app) setTheme(theme string) {
	a.updateSettings(func(current *settings.Settings) { current.Appearance.Theme = theme })
}

func (a *app) setInterfaceScale(scale float64) {
	if a.prefs.Appearance.Scale == scale {
		return
	}
	a.updateSettingsWithScale(func(current *settings.Settings) { current.Appearance.Scale = scale })
}

// A reset starts a new save queue. Waiting for old key presses could let the
// reset overwrite an unrelated setting changed just after it.
func (a *app) resetWithScale(change func(*settings.Settings)) {
	a.scaleReset.Add(1)
	a.scaleSave = nil
	a.updateSettingsWithScale(change)
}

func (a *app) updateSettingsWithScale(change func(*settings.Settings)) {
	reset := a.scaleReset.Load()
	save := a.savingSettings(func(s *settings.Settings) {
		scale := s.Appearance.Scale
		change(s)
		if a.scaleReset.Load() != reset {
			s.Appearance.Scale = scale
		}
	})
	// Choosing a preset can remove the previous intermediate step and shift the index.
	a.scale, _, _ = scalePresets(a.prefs.Appearance.Scale)
	before, done := a.scaleSave, make(chan struct{})
	a.scaleSave = done
	a.pendingScaleSaves++
	a.async(func() {
		if before != nil {
			<-before
		}
		save()
		a.post(func() {
			a.pendingScaleSaves--
			if a.scaleSave != done {
				return
			}
			a.scaleSave = nil
			// A failed save posts an error but no settings change.
			if saved := a.settings.Get().Appearance.Scale; saved != a.prefs.Appearance.Scale {
				a.prefs.Appearance.Scale = saved
				a.scale, _, _ = scalePresets(saved)
				a.settingsRevision++
				a.overlayStyleChanged()
			}
		})
		close(done)
	})
}

func (a *app) adjustInterfaceScale(step int) {
	if step == 0 {
		a.setInterfaceScale(1)
		return
	}
	i := slices.Index(settings.Scales, a.prefs.Appearance.Scale)
	a.setInterfaceScale(settings.Scales[min(max(i+step, 0), len(settings.Scales)-1)])
}

func (a *app) setFont(font string) {
	a.updateSettings(func(current *settings.Settings) { current.Appearance.Font = font })
}

// fontChanged clears cached overlay text measurements and redraws floating
// windows and open meeting details in the new reading font.
func (a *app) fontChanged() {
	a.ov.textW = nil
	a.ov.live = liveFace{}
	a.ov.stream.h = 0
	if a.mv.detail != nil {
		a.rebuildMeetingDetail()
	}
	a.overlayStyleChanged()
	a.invalidatePaletteOverlays()
}

func (a *app) setReduceMotion(on bool) {
	a.updateSettings(func(current *settings.Settings) { current.Appearance.ReduceMotion = on })
}

// Hiding a link never disables a feature. Restore legacy disabled pages
// only when explicitly switched back on in Appearance.
func (a *app) setSidebarVisible(path string, show bool) {
	if !sidebarOptional(path) {
		return
	}
	id := path[1:]
	enable := show && a.prefs.Features.IsHidden(id)
	a.updateSettings(func(s *settings.Settings) {
		without := func(ids []string) []string {
			return slices.DeleteFunc(slices.Clone(ids), func(item string) bool { return item == id })
		}
		if enable {
			if path == tasksPath {
				s.Features.TasksOn = true
			} else {
				s.Features.Hidden = without(s.Features.Hidden)
			}
		}
		s.Appearance.SidebarHidden = without(s.Appearance.SidebarHidden)
		if !show {
			s.Appearance.SidebarHidden = append(s.Appearance.SidebarHidden, id)
		}
	})
	if enable && path == tasksPath {
		a.openTasks()
	}
}

func (a *app) setNotesOn(on bool)    { a.setFeatureOn(settings.HideNotes, on) }
func (a *app) setMeetingsOn(on bool) { a.setFeatureOn(settings.HideMeetings, on) }

func (a *app) setTasksFeatureOn(on bool) {
	a.updateSettings(func(current *settings.Settings) { current.Features.TasksOn = on })
}

// setFeatureOn turns Notes or Meetings on or off: its page, shortcut and the rest.
func (a *app) setFeatureOn(id string, on bool) {
	a.updateSettings(func(current *settings.Settings) {
		hidden := slices.DeleteFunc(slices.Clone(current.Features.Hidden), func(have string) bool { return have == id })
		if !on {
			hidden = append(hidden, id)
		}
		current.Features.Hidden = hidden
	})
}

// syncSavedPalette puts the saved accent in appearance, unless one is
// still being saved.
func (a *app) syncSavedPalette(appearance *settings.Appearance) {
	if !a.paletteSavePending {
		appearance.Palette = a.settings.Get().Appearance.Palette
	}
}

func (a *app) setCardTint(color string) {
	a.updateSettings(func(s *settings.Settings) { s.Appearance.CardTint = color })
}

func (a *app) setPaletteColor(color string) {
	if a.prefs.Appearance.Palette == color {
		return
	}
	a.prefs.Appearance.Palette = color
	a.settingsRevision++
	a.paletteSavePending = true
	a.invalidatePaletteOverlays()
	store := a.settings
	revision := a.paletteRevision.Add(1)
	a.async(func() {
		err := store.Update(context.Background(), func(s *settings.Settings) {
			if a.paletteRevision.Load() == revision {
				s.Appearance.Palette = color
			}
		})
		a.post(func() {
			if a.paletteRevision.Load() != revision {
				return
			}
			a.paletteSavePending = false
			if err != nil {
				saved := store.Get().Appearance.Palette
				a.prefs.Appearance.Palette = saved
				a.settingsRevision++
				a.invalidatePaletteOverlays()
				a.toast(i18n.T("Could not save the settings: %v", err))
			}
		})
	})
}
