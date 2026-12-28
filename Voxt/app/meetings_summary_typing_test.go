package main

import (
	"strings"
	"testing"
	"time"

	"github.com/egoist/mygo/ui"

	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// While the summary is written the card shows the timer; a summary that
// failed shows nothing pending.
func TestMeetingSummaryPendingShowsTheTimer(t *testing.T) {
	a, _, _ := newTestApp(t)
	f := (&fakeTimers{}).install(a)
	a.now = f.clock
	summarizing := true
	began := f.clock().Add(-2 * time.Second) // the meeting ended a day before: the timer counts from this summary's start
	a.meetSummarizing = func(id string) (time.Time, bool) { return began, id == "m3" && summarizing }
	a.mv.detail = &meetingDetail{id: "m3", meeting: store.Meeting{ID: "m3", Status: store.MeetingDone, EndedAt: f.clock().Add(-24 * time.Hour)}}
	pending := &meetingDetailViewState{ID: "m3", Title: "周会", CanUseLLM: true}
	a.mv.detailView = pending
	a.applySummaryTyping(pending, a.mv.detail.meeting)
	if !pending.Summary.Pending {
		t.Fatalf("a meeting being summarized shows no pending summary: %+v", pending.Summary)
	}
	if w := pending.Working; w == nil || w.Doing != "summary" || !w.Since.Equal(began) {
		t.Fatalf("a summary being written shows no timer from its start: %+v", w)
	}

	// The summary failed (a wrong API key fails in a second): the rebuild
	// that Updated runs shows "No summary yet.", not the pending line.
	summarizing = false
	failed := &meetingDetailViewState{ID: "m3", Title: "周会", CanUseLLM: true}
	a.mv.detailView = failed
	a.applySummaryTyping(failed, a.mv.detail.meeting)
	if failed.Summary.Pending || failed.Summary.Draft != nil || failed.Working != nil {
		t.Fatalf("a failed summary still shows as being written: %+v", failed.Summary)
	}
}

// TestMeetingSummaryDraftShows: the summary shows as the model writes it,
// stays while the detail reads the written one back, and then shows once.
func TestMeetingSummaryDraftShows(t *testing.T) {
	a, _, _ := newTestApp(t)
	f := (&fakeTimers{}).install(a)
	a.now = f.clock
	summarizing := true
	a.meetSummarizing = func(id string) (time.Time, bool) { return f.clock(), id == "m4" && summarizing }
	a.mv.detail = &meetingDetail{id: "m4", meeting: store.Meeting{ID: "m4", Status: store.MeetingDone}}
	a.mv.detailView = &meetingDetailViewState{ID: "m4", Title: "周会", CanUseLLM: true}
	a.meetingDraft("m4", meeting.Summary{Title: "周会总结", Body: "确定了发布"})
	if d := a.mv.detailView.Summary.Draft; d == nil || d.Title != "周会总结" || d.Body != "确定了发布" || !a.mv.detailView.Summary.Pending {
		t.Fatalf("the draft does not show: %+v", a.mv.detailView.Summary)
	}

	// Written: the detail still holds the meeting without it while it reads
	// it back. The draft stays, so the card does not go blank and come back.
	summarizing = false
	a.mv.detail.loadPending = true
	a.rebuildMeetingDetail()
	if s := a.mv.detailView.Summary; s.Draft == nil || s.Draft.Body != "确定了发布" || s.Pending {
		t.Fatalf("the draft went before the written summary came: %+v", s)
	}

	blob, err := meeting.Summary{Title: "周会总结", Body: "确定了发布时间。", GeneratedAt: f.clock()}.EncodeJSON()
	if err != nil {
		t.Fatal(err)
	}
	a.mv.detail.loadPending = false
	a.mv.detail.meeting.Summary = blob
	a.rebuildMeetingDetail()
	if s := a.mv.detailView.Summary; !s.Present || s.Body != "确定了发布时间。" || s.Draft != nil {
		t.Errorf("the written summary does not show at once: %+v", s)
	}

	// Asked again: the summary before shows, with the timer, until the
	// new one's first words replace it.
	summarizing = true
	a.rebuildMeetingDetail()
	if v := a.mv.detailView; !v.Summary.Present || v.Working == nil || v.Working.Doing != "summary" {
		t.Fatalf("a summary asked again shows no timer under the old one: %+v %+v", v.Summary, v.Working)
	}
	a.meetingDraft("m4", meeting.Summary{Title: "新的"})
	if s := a.mv.detailView.Summary; s.Present || s.Draft == nil || s.Draft.Title != "新的" {
		t.Errorf("the new summary's first words do not replace the old one: %+v", s)
	}
}

// The newest runes of a draft fade in; the rest keep the text's color.
func TestFadeTail(t *testing.T) {
	ink := ui.RGB(10, 20, 30)
	text := strings.Repeat("会", 40)
	spans := fadeTail(text, ink)
	var all strings.Builder
	for _, s := range spans {
		all.WriteString(s.Text)
	}
	if all.String() != text {
		t.Fatalf("the spans say %q", all.String())
	}
	if spans[0].Color != ink || len(spans) != 1+summaryFadeRunes {
		t.Fatalf("the older text does not keep its color: %d spans, first %+v", len(spans), spans[0].Color)
	}
	for i := 2; i < len(spans); i++ {
		if spans[i].Color.A >= spans[i-1].Color.A {
			t.Fatalf("rune %d is not fainter than the one before it", i)
		}
	}
	if short := fadeTail("ab", ink); len(short) != 3 || short[0].Text != "" {
		t.Fatalf("a short draft: %+v", short)
	}
}
