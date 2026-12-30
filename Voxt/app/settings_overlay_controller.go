package main

import (
	"time"

	"github.com/egoist/mygo"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

const ovSaveDelay = 400 * time.Millisecond

func (a *app) overlaySettingsModel() settingsOverlayViewState {
	state := buildSettingsOverlayViewState(i18n.CurrentTranslator(), a.prefs.Overlay)
	state.CardTint = a.prefs.Appearance.CardTint
	state.Dark, state.Palette, state.Font = a.prefs.Overlay.Dark, a.prefs.Appearance.Palette, settings.ResolveFont(a.prefs.Appearance.Font)
	state.CardMaterial = a.prefs.Appearance.CardMaterial
	return state
}

// loadOverlayForm sets the controls from the settings, unless a change
// waits to be saved (the sliders move).
func (a *app) loadOverlayForm() {
	f := &a.settingsForm.ovStyle
	if !f.saveAt.IsZero() {
		return
	}
	o := a.prefs.Overlay
	f.position = 0
	if o.Position == "top" {
		f.position = 1
	}
	f.opacity, f.radius, f.margin, f.showTime = o.Opacity, o.Radius, o.Margin, o.ShowTime
	f.liveText = !o.HideLiveText
	f.liveLayout = 0
	if o.LiveLines {
		f.liveLayout = 1
	}
	f.colors = map[string]int{settings.FaceLight: 1, settings.FaceDark: 2}[o.Face]
	f.align = map[string]int{settings.AlignLeft: 1}[o.Align]
}

// overlayEdited applies the controls: at once to the overlay and the
// preview, to the settings after ovSaveDelay without another change.
func (a *app) overlayEdited() {
	f := &a.settingsForm.ovStyle
	o := f.overlay()
	o.Dark = a.prefs.Overlay.Dark // resolved, not stored: resolveOverlayFace compares
	if o.Position != a.prefs.Overlay.Position || o.Margin != a.prefs.Overlay.Margin {
		a.prefs.Panel = settings.Panel{} // the place set here is the one to see
	}
	a.prefs.Overlay = o
	a.resolveOverlayFace()
	a.overlayStyleChanged()
	if a.win == nil {
		panel := a.prefs.Panel
		a.updateSettings(func(s *settings.Settings) { s.Overlay, s.Panel = o, panel })
		return
	}
	at := time.Now()
	f.saveAt = at
	time.AfterFunc(ovSaveDelay, func() {
		a.post(func() {
			if f.saveAt != at {
				return // a later change saves
			}
			f.saveAt = time.Time{}
			o, panel := a.prefs.Overlay, a.prefs.Panel
			a.updateSettings(func(s *settings.Settings) { s.Overlay, s.Panel = o, panel })
		})
	})
}

// previewSession is the recording the preview shows: Transcribe, seven
// seconds in, a few words on the waveform (bars 4 to 20 high, as speech
// moves them).
func previewSession() session.Snapshot {
	t0 := time.Date(2026, 1, 1, 9, 0, 0, 0, time.UTC)
	levels := []float64{0.22, 0.38, 0.52, 0.66, 0.3, 0.2, 0.36, 0.6, 0.76, 0.42, 0.22, 0.4, 0.58, 0.32, 0.24, 0.48}
	return session.Snapshot{Kind: store.KindTranscribe, State: session.Recording, StartedAt: t0, HeardAt: t0, StoppedAt: t0.Add(7 * time.Second), Levels: levels}
}

// resolveOverlayFace sets Overlay.Dark from Overlay.Face, the Appearance
// theme and the system's (wall 181), and redraws the overlays when it
// changed.
func (a *app) resolveOverlayFace() {
	dark := settings.OverlayDark(a.prefs, a.systemDark)
	if dark == a.prefs.Overlay.Dark {
		return
	}
	a.prefs.Overlay.Dark = dark
	a.overlayStyleChanged()
	a.invalidatePaletteOverlays()
}

// systemThemeChanged keeps the system's light or dark for the overlays
// that follow it. Main thread.
func (a *app) systemThemeChanged() {
	a.systemDark = mygo.Theme.IsDark()
	a.resolveOverlayFace()
}
