package main

// A meeting's own context: the text the user writes for the next meeting
// (settings, taken by the meeting that starts) and for one meeting (its row).
// One sheet edits both (meeting_context_view.go).

import (
	"context"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// nextMeetingContextID is the sheet's id for the next meeting's context.
const nextMeetingContextID = "next"

func (a *app) setNextMeetingContext(text string) {
	if text = strings.TrimSpace(text); text != a.prefs.Features.Meeting.NextContext {
		a.updateSettings(func(current *settings.Settings) { current.Features.Meeting.NextContext = text })
	}
}

// clearNextMeetingContext empties the setting once a meeting has taken
// text, unless the user has written another meanwhile.
func (a *app) clearNextMeetingContext(text string) {
	if text != "" && a.prefs.Features.Meeting.NextContext == text {
		a.setNextMeetingContext("")
	}
}

// restoreNextMeetingContext gives a discarded meeting's context back to
// the next one: the meeting's row held the only copy. What the user has
// written for the next meeting meanwhile stays.
func (a *app) restoreNextMeetingContext(text string) {
	if a.prefs.Features.Meeting.NextContext == "" {
		a.setNextMeetingContext(text)
	}
}

func (a *app) setMeetingContext(id, text string) {
	text = strings.TrimSpace(text)
	if detail := a.mv.detail; detail != nil && detail.id == id {
		if detail.meeting.Context == text {
			return
		}
		detail.meeting.Context = text // shown at once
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

// The fixture demo records the saves.

func (host *meetingDemoHost) setNextMeetingContext(text string) {
	host.record("setNextMeetingContext %q", text)
}

func (host *meetingDemoHost) setMeetingContext(id, text string) {
	host.record("setMeetingContext %s %q", id, text)
}
