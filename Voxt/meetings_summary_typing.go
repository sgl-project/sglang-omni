package main

// A meeting's summary shows as the model writes it: the words come in at the
// model's pace, the newest few fading in. A written summary shows at once.

import (
	"time"

	"github.com/egoist/mygo/ui"

	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// summaryFadeRunes is how many of a draft's newest runes fade in.
const summaryFadeRunes = 24

type summaryTyping struct {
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

// applySummaryTyping puts the summary being written, or its draft, on the
// summary card.
func (a *app) applySummaryTyping(view *meetingDetailViewState, stored store.Meeting) {
	t := &a.mv.typing
	var since time.Time
	summarizing := false
	if a.meetSummarizing != nil {
		since, summarizing = a.meetSummarizing(stored.ID)
	}
	draft, streamed := t.drafts[stored.ID]
	written := streamed && (draft.Title != "" || draft.Body != "")
	switch {
	case summarizing && written:
		view.Working = &meetingWork{Doing: "summary", Since: since}
		view.Summary = meetingSummaryViewState{Pending: true, Draft: &meetingSummaryDraft{Title: draft.Title, Body: draft.Body}}
	case summarizing:
		// Asked again, the summary before shows until the new one's first words.
		view.Working = &meetingWork{Doing: "summary", Since: since}
		view.Summary.Pending = !view.Summary.Present && view.CanUseLLM
	case view.Summary.Present:
		delete(t.drafts, stored.ID)
	case written && a.mv.detail != nil && a.mv.detail.loadPending:
		// Written, and the detail is reading it back: the draft stays until then.
		view.Summary = meetingSummaryViewState{Draft: &meetingSummaryDraft{Title: draft.Title, Body: draft.Body}}
	default:
		delete(t.drafts, stored.ID) // it failed
	}
}

// fadeTail is text as spans in color, its last summaryFadeRunes runes
// fading in: the newest the faintest.
func fadeTail(text string, color ui.Color) []ui.Span {
	r := []rune(text)
	from := max(0, len(r)-summaryFadeRunes)
	spans := []ui.Span{{Text: string(r[:from]), Color: color}}
	for i := from; i < len(r); i++ {
		fresh := float32(i-from+1) / float32(len(r)-from) // 1 for the newest
		spans = append(spans, ui.Span{Text: string(r[i]), Color: color.Alpha(1 - 0.85*fresh)})
	}
	return spans
}
