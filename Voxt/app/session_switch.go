package main

// Switching a session's feature while it records (#5577):
// another feature's shortcut, or Tab, changes what the words become without saying them again.

import (
	"slices"

	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// switchFeature is the feature of a session that can still switch
// (hotkey's name, which is the store's kind), "" for none: a try, a
// note, a task, a retry, or one past recognition.
func (a *app) switchFeature() string {
	s := a.sess
	if !s.Switchable || s.State != session.Recording && s.State != session.Recognizing {
		return ""
	}
	return string(s.Kind)
}

// switching is the current session for hotkey routing: its feature now
// and the one it started with; the zero value when it cannot switch.
func (a *app) switching() hotkey.Switching {
	current := a.switchFeature()
	if current == "" {
		return hotkey.Switching{}
	}
	return hotkey.Switching{Current: current, Start: string(a.sess.StartKind)}
}

// modeHotkeyGeneration numbers each session that may switch, for Tab's
// binding: an event acts only on the session it was bound for. 0: Tab is
// not bound.
func (a *app) modeHotkeyGeneration() uint64 {
	identity := ""
	if a.switchFeature() != "" && hotkey.NextFeature(a.switchFeature(), a.featureShown) != "" {
		identity = a.sess.ID
	}
	if identity == "" {
		a.hotkeyModeIdentity = ""
		return 0
	}
	if identity != a.hotkeyModeIdentity {
		a.hotkeyModeGeneration++
		a.hotkeyModeIdentity = identity
	}
	return a.hotkeyModeGeneration
}

// featureShown says whether a voice feature is shown (Settings hides
// some): a switch never goes to a hidden one.
func (a *app) featureShown(feature string) bool { return !a.prefs.Features.IsHidden(feature) }

// switchNext is Tab while a session records: the next shown feature.
func (a *app) switchNext() {
	a.switchFeatureTo(hotkey.NextFeature(a.switchFeature(), a.featureShown))
}

// switchFeatureTo makes feature the current session's. The Rewrite card's
// input box goes with Rewrite: it opens over the app the session started
// in when the session switches to Rewrite, as with Rewrite's shortcut,
// and closes when it leaves: the words go the new feature's way, into
// that app. keep: another feature's shortcut left it, and the card stays,
// with what was typed there.
func (a *app) switchFeatureTo(feature string, keep ...bool) {
	if feature == "" || a.switchFeature() == "" || !a.featureShown(feature) {
		return
	}
	boxed := a.box.open && a.box.session == a.sess.ID
	if !a.mgr.Switch(a.sess.ID, store.Kind(feature)) {
		return
	}
	switch {
	case boxed && feature != hotkey.Rewrite && slices.Contains(keep, true):
		back := a.giveFrontBack(a.box.target.PID)
		a.box.session = "" // the recording is no longer the card's
		a.boxShare.reset()
		a.boxSync()
		back()
	case boxed && feature != hotkey.Rewrite:
		back := a.giveFrontBack(a.box.target.PID)
		a.rememberAskDraft()
		a.closeBoxWindow()
		a.dropBox()
		a.boxSync()
		back()
	case !boxed && feature == hotkey.Rewrite:
		a.showBox(a.sess.Target, a.sess.ID)
	}
}
