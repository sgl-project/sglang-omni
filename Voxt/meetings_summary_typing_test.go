package main

import (
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

func TestTypedParts(t *testing.T) {
	for _, tc := range []struct {
		shown int
		want  []string
	}{
		{0, []string{"", "", ""}},
		{2, []string{"会议", "", ""}},
		{4, []string{"会议总结", "", ""}},
		{6, []string{"会议总结", "ab", ""}},
		{99, []string{"会议总结", "abc", "x"}},
	} {
		if got := typedParts(tc.shown, "会议总结", "abc", "x"); !slices.Equal(got, tc.want) {
			t.Errorf("shown %d: %q, want %q", tc.shown, got, tc.want)
		}
	}
}

// A summary that just arrived types out once; an older one shows at once;
// a meeting that just ended types its title while the summary is written.
func TestMeetingSummaryTypesOutOnce(t *testing.T) {
	a, _, _ := newTestApp(t)
	f := (&fakeTimers{}).install(a)
	a.now = f.clock
	fresh := meeting.Summary{Title: "周会总结", Body: strings.Repeat("确定了发布时间，测试在周四完成，文档周三前更新。", 6), Todos: []string{"周五前发布"}, GeneratedAt: f.clock()}
	blob, err := fresh.EncodeJSON()
	if err != nil {
		t.Fatal(err)
	}
	a.mv.detail = &meetingDetail{id: "m1", meeting: store.Meeting{ID: "m1", Status: store.MeetingDone, Summary: blob, EndedAt: f.clock()}}
	a.rebuildMeetingDetail()
	view := a.mv.detailView
	if !view.Summary.Typing || view.Summary.Shown != 0 {
		t.Fatalf("a fresh summary did not start typing: %+v", view.Summary)
	}
	f.advance(time.Second)
	if s := a.mv.detailView.Summary; !s.Typing || s.Shown == 0 || s.Shown >= summaryTypeTotal(*a.mv.detailView) {
		t.Fatalf("after a second: %+v", s)
	}
	f.advance(10 * time.Second)
	if s := a.mv.detailView.Summary; s.Typing {
		t.Fatalf("the summary did not finish typing: %+v", s)
	}
	a.rebuildMeetingDetail() // opening it again in this run shows it at once
	if a.mv.detailView.Summary.Typing {
		t.Fatal("the summary typed out twice")
	}

	old := meeting.Summary{Title: "旧会议", GeneratedAt: f.clock().Add(-time.Hour)}
	blob, _ = old.EncodeJSON()
	a.mv.detail = &meetingDetail{id: "m2", meeting: store.Meeting{ID: "m2", Status: store.MeetingDone, Summary: blob}}
	a.rebuildMeetingDetail()
	if a.mv.detailView.Summary.Typing {
		t.Fatal("an old summary typed out")
	}

	summarizing := true
	began := f.clock().Add(-2 * time.Second) // the meeting ended a day before: the timer counts from this summary's start
	a.meetSummarizing = func(id string) (time.Time, bool) { return began, id == "m3" && summarizing }
	pending := &meetingDetailViewState{ID: "m3", Title: "周会", Meta: "今天 10:00", CanUseLLM: true}
	a.mv.detail = &meetingDetail{id: "m3", meeting: store.Meeting{ID: "m3", Status: store.MeetingDone, EndedAt: f.clock().Add(-24 * time.Hour)}}
	a.mv.detailView = pending
	a.applySummaryTyping(pending, a.mv.detail.meeting)
	if !pending.Summary.Pending || !pending.Summary.Typing {
		t.Fatalf("a meeting being summarized shows no pending summary: %+v", pending.Summary)
	}
	if w := pending.Working; w == nil || w.Doing != "summary" || !w.Since.Equal(began) {
		t.Fatalf("a summary being written shows no timer from its start: %+v", w)
	}
	f.advance(5 * time.Second)
	if got := a.mv.detailView.Summary.Shown; got != summaryTypeTotal(*pending) {
		t.Fatalf("pending title typed %d of %d", got, summaryTypeTotal(*pending))
	}

	// The summary failed (a wrong API key fails in a second): the rebuild
	// that Updated runs shows "No summary yet.", not the pending line.
	summarizing = false
	failed := &meetingDetailViewState{ID: "m3", Title: "周会", Meta: "今天 10:00", CanUseLLM: true}
	a.mv.detailView = failed
	a.applySummaryTyping(failed, a.mv.detail.meeting)
	if failed.Summary.Pending || failed.Summary.Typing || failed.Working != nil {
		t.Fatalf("a failed summary still shows as being written: %+v", failed.Summary)
	}
}

// TestMeetingSummaryDraftShows: the summary shows as the model writes it,
// and, once written, does not type out a second time.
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

	summarizing = false
	blob, err := meeting.Summary{Title: "周会总结", Body: "确定了发布时间。", GeneratedAt: f.clock()}.EncodeJSON()
	if err != nil {
		t.Fatal(err)
	}
	a.mv.detail.meeting.Summary = blob
	a.rebuildMeetingDetail()
	if s := a.mv.detailView.Summary; !s.Present || s.Typing || s.Draft != nil {
		t.Errorf("the streamed summary typed out again or kept its draft: %+v", s)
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
