package main

// A meeting's own context: the text the user writes for the next meeting
// on the Meetings page (settings, taken by the meeting that starts) and
// the one on a meeting's page (its row). Both fields save as the speech
// context does (autosaveState).

import (
	"context"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func (a *app) autosaveNextMeetingContext(changed, focused bool) {
	a.autosaveState(changed, focused, &a.mvUI.next, a.saveNextMeetingContext)
}

func (a *app) saveNextMeetingContext() {
	field := &a.mvUI.next
	field.dirty = false
	text := strings.TrimSpace(field.text)
	field.seen = text
	if text != a.prefs.Features.Meeting.NextContext {
		a.updateSettings(func(current *settings.Settings) { current.Features.Meeting.NextContext = text })
	}
}

// takeNextMeetingContext is the context the meeting that starts now gets,
// with what was typed just before Start.
func (a *app) takeNextMeetingContext() string {
	if a.mvUI.next.dirty {
		a.saveNextMeetingContext()
	}
	return a.prefs.Features.Meeting.NextContext
}

// clearNextMeetingContext empties the setting once a meeting has taken
// text, unless the user has written another meanwhile.
func (a *app) clearNextMeetingContext(text string) {
	if text != "" && a.prefs.Features.Meeting.NextContext == text {
		a.updateSettings(func(current *settings.Settings) { current.Features.Meeting.NextContext = "" })
	}
}

// restoreNextMeetingContext gives a discarded meeting's context back to
// the next one: the meeting's row held the only copy. What the user has
// written for the next meeting meanwhile stays.
func (a *app) restoreNextMeetingContext(text string) {
	if text != "" && a.prefs.Features.Meeting.NextContext == "" && !a.mvUI.next.dirty {
		a.updateSettings(func(current *settings.Settings) { current.Features.Meeting.NextContext = text })
	}
}

func (a *app) autosaveMeetingContext(id string, changed, focused bool) {
	local := a.mvUI.detail
	if local == nil {
		return
	}
	a.autosaveState(changed, focused, &local.context, func() { a.saveMeetingContext(id, &local.context) })
}

// flushMeetingContext saves an edit the typing timer has not saved yet,
// before the meeting's page closes or shows another meeting.
func (a *app) flushMeetingContext() {
	if local, detail := a.mvUI.detail, a.mv.detail; local != nil && detail != nil && local.context.dirty {
		a.saveMeetingContext(detail.id, &local.context)
	}
}

func (a *app) saveMeetingContext(id string, field *speechContextState) {
	field.dirty = false
	text := strings.TrimSpace(field.text)
	field.seen = text
	if detail := a.mv.detail; detail != nil && detail.id == id {
		if detail.meeting.Context == text {
			return
		}
		detail.meeting.Context = text // shown at once: the field follows the saved text
		a.rebuildMeetingDetail()
	}
	repo := a.lib.store.Meetings()
	a.async(func() {
		err := repo.SetMeetingContext(context.Background(), id, text)
		a.post(func() {
			if err != nil {
				a.logs.Append(core.LogEntry{Time: time.Now(), Source: meetingLogSource, Level: core.SeverityWarning, Message: "meeting context: " + err.Error()})
			}
			if detail := a.mv.detail; detail != nil && detail.id == id {
				a.loadMeetingDetail(id) // a read that began before the save would show the old text
			}
		})
	})
}

// The fixture demo records the fields' edits and saves.

func (host *meetingDemoHost) autosaveNextMeetingContext(changed, focused bool) {
	if demoContextEdit(&host.pageUI.next, changed, focused) {
		host.record("autosaveNextMeetingContext %t %t", changed, focused)
	}
}
func (host *meetingDemoHost) autosaveMeetingContext(id string, changed, focused bool) {
	if local := host.pageUI.detail; local != nil && demoContextEdit(&local.context, changed, focused) {
		host.record("autosaveMeetingContext %s %t %t", id, changed, focused)
	}
}

// demoContextEdit follows a context field as the app's autosave does: true
// for an edit, and for the save when an edited field loses the focus.
func demoContextEdit(field *speechContextState, changed, focused bool) bool {
	if changed {
		field.dirty = true
		return true
	}
	if field.dirty && !focused {
		field.dirty = false
		return true
	}
	return false
}
