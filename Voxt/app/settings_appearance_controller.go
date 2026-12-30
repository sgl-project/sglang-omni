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
	a.updateSettings(func(current *settings.Settings) { current.Appearance.Scale = scale })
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

// syncSavedPalette puts the saved colours in appearance, unless a change is
// still being saved.
func (a *app) syncSavedPalette(appearance *settings.Appearance) {
	if !a.paletteSavePending {
		saved := a.settings.Get().Appearance
		appearance.Palette = saved.Palette
		appearance.Background = saved.Background
	}
}

func (a *app) setCardTint(color string) {
	a.updateSettings(func(s *settings.Settings) { s.Appearance.CardTint = color })
}

func (a *app) setPaletteColor(color string) {
	a.setPaletteColors(color, a.prefs.Appearance.Background)
}

func (a *app) setPaletteColors(accent, background string) {
	if a.prefs.Appearance.Palette == accent && a.prefs.Appearance.Background == background {
		return
	}
	a.prefs.Appearance.Palette = accent
	a.prefs.Appearance.Background = background
	a.settingsRevision++
	a.paletteSavePending = true
	a.invalidatePaletteOverlays()
	store := a.settings
	revision := a.paletteRevision.Add(1)
	a.async(func() {
		err := store.Update(context.Background(), func(s *settings.Settings) {
			if a.paletteRevision.Load() == revision {
				s.Appearance.Palette = accent
				s.Appearance.Background = background
			}
		})
		a.post(func() {
			if a.paletteRevision.Load() != revision {
				return
			}
			a.paletteSavePending = false
			if err != nil {
				saved := store.Get().Appearance
				a.prefs.Appearance.Palette = saved.Palette
				a.prefs.Appearance.Background = saved.Background
				a.settingsRevision++
				a.invalidatePaletteOverlays()
				a.toast(i18n.T("Could not save the settings: %v", err))
			}
		})
	})
}
