package main

// A fresh meeting summary types itself out: its title, then the text, then
// the to-dos, at a steady pace. While the meeting manager writes it, the
// meeting's title and time type out with a line that the summary is being
// written, so the wait after a meeting reads as work in progress. A summary
// types once per run; an older one shows at once.

import (
	"time"
	"unicode/utf8"

	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

const (
	summaryTypeFrame = 33 * time.Millisecond
	// summaryTypeRate is runes a second: a few hundred characters take
	// five to eight seconds.
	summaryTypeRate = 45.0
	// summaryFresh is how recent a summary must be to type out.
	summaryFresh = 2 * time.Minute
)

type summaryTyping struct {
	key     string // "summary:" or "pending:" + meeting ID
	shown   int
	ticking bool
	done    map[string]bool // summaries that typed out (or showed) in this run
	// drafts: the summaries the model is writing, as they stream in.
	drafts map[string]meeting.Summary
}

// meetingDraft shows the summary of meeting id as the model writes it.
func (a *app) meetingDraft(id string, draft meeting.Summary) {
	t := &a.mv.typing
	if t.drafts == nil {
		t.drafts = map[string]meeting.Summary{}
	}
	t.drafts[id] = draft
	if a.mv.detail != nil && a.mv.detail.id == id && a.mv.detailView != nil {
		a.applySummaryTyping(a.mv.detailView, a.mv.detail.meeting)
	}
}

// applySummaryTyping decides how much of the summary card shows, and keeps
// typing it out.
func (a *app) applySummaryTyping(view *meetingDetailViewState, stored store.Meeting) {
	t := &a.mv.typing
	if t.done == nil {
		t.done = map[string]bool{}
	}
	now := a.now()
	key := ""
	var since time.Time
	summarizing := false
	if a.meetSummarizing != nil {
		since, summarizing = a.meetSummarizing(stored.ID)
	}
	draft, streamed := t.drafts[stored.ID]
	if !summarizing {
		delete(t.drafts, stored.ID)
	}
	switch {
	case view.CanUseLLM && summarizing && (draft.Title != "" || draft.Body != ""):
		view.Working = &meetingWork{Doing: "summary", Since: since}
		view.Summary = meetingSummaryViewState{Pending: true, Draft: &meetingSummaryDraft{Title: draft.Title, Body: draft.Body}}
		return
	case view.CanUseLLM && summarizing && view.Summary.Present:
		// Asked again: the summary before shows until the new one's first words.
		view.Working = &meetingWork{Doing: "summary", Since: since}
		return
	case view.Summary.Present:
		summary, _ := meeting.ParseStoredSummary(stored.Summary)
		if streamed {
			t.done[stored.ID] = true // it showed as the model wrote it: no typing it out again
		}
		if !t.done[stored.ID] && !summary.GeneratedAt.IsZero() && now.Sub(summary.GeneratedAt) < summaryFresh {
			key = "summary:" + stored.ID
		}
		if key == "" {
			t.done[stored.ID] = true
		}
	case view.CanUseLLM && summarizing:
		view.Summary.Pending = true
		view.Working = &meetingWork{Doing: "summary", Since: since}
		key = "pending:" + stored.ID
	}
	if key == "" {
		return
	}
	if t.key != key {
		t.key, t.shown = key, 0
	}
	total := summaryTypeTotal(*view)
	view.Summary.Typing, view.Summary.Shown = true, min(t.shown, total)
	if view.Summary.Pending {
		view.Summary.Typed = typedParts(view.Summary.Shown, view.Title, view.Meta)
		view.Summary.PendingDone = view.Summary.Shown >= total
	} else {
		view.Summary.Typed = typedParts(view.Summary.Shown, append([]string{view.Summary.Title, view.Summary.Body}, view.Summary.Todos...)...)
	}
	if t.shown >= total {
		if !view.Summary.Pending {
			t.done[stored.ID] = true
			view.Summary.Typing = false
		}
		return
	}
	a.tickSummaryTyping(key)
}

func (a *app) tickSummaryTyping(key string) {
	t := &a.mv.typing
	if t.ticking {
		return
	}
	t.ticking = true
	a.later(summaryTypeFrame, func() {
		t.ticking = false
		view := a.mv.detailView
		if t.key != key || view == nil || a.mv.detail == nil {
			return
		}
		t.shown += max(1, int(summaryTypeRate*summaryTypeFrame.Seconds()+0.5))
		a.applySummaryTyping(view, a.mv.detail.meeting)
	})
}

// summaryTypeTotal is how many runes the card types: the summary's title,
// text and to-dos, or the meeting's title and time while it is pending.
func summaryTypeTotal(view meetingDetailViewState) int {
	if view.Summary.Pending {
		return utf8.RuneCountInString(view.Title) + utf8.RuneCountInString(view.Meta)
	}
	n := utf8.RuneCountInString(view.Summary.Title) + utf8.RuneCountInString(view.Summary.Body)
	for _, todo := range view.Summary.Todos {
		n += utf8.RuneCountInString(todo)
	}
	return n
}

// typedParts cuts texts to the first shown runes in order; a part not reached
// yet is "", and the part being typed is the last non-empty one.
func typedParts(shown int, texts ...string) []string {
	out := make([]string, len(texts))
	for i, text := range texts {
		n := utf8.RuneCountInString(text)
		if shown >= n {
			out[i], shown = text, shown-n
			continue
		}
		out[i] = string([]rune(text)[:shown])
		break
	}
	return out
}
