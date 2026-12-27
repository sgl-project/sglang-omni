package main

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

type meetingChatFunc func(llm.Request) (llm.Response, error)

func (f meetingChatFunc) Chat(_ context.Context, req llm.Request) (llm.Response, error) {
	return f(req)
}

func TestMeetingFollowUpStreams(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.local = readyLocal()
	tt.SetSize(windowWidth, 1400)
	repo := a.lib.store.Meetings()
	ctx := context.Background()
	rec, err := repo.CreateMeeting(ctx, store.Meeting{ID: "follow", CreatedAt: time.Now(), Status: store.MeetingDone, Mode: store.MeetingModeMeeting})
	if err != nil {
		t.Fatal(err)
	}
	if err := repo.AppendSegments(ctx, rec.Seq, []store.MeetingSegment{{Source: store.SegmentMic, Text: "Budget approved."}}); err != nil {
		t.Fatal(err)
	}
	a.navigate("/meetings")
	a.openMeetingDetail(rec.ID)
	click(t, tt, "Summary")
	var chat meetingChatFunc
	a.meetMgr = meeting.NewManager(meeting.Config{
		Store:    repo,
		Settings: func() settings.Meeting { return settings.Meeting{} },
		LLM:      func(context.Context, string) (meeting.SummaryChat, error) { return chat, nil },
	})
	chat = func(req llm.Request) (llm.Response, error) {
		if req.OnDelta == nil {
			t.Fatal("missing stream callback")
		}
		req.OnDelta("预算")
		if v := a.mv.detailView; !v.Answering || v.DraftAnswer != "预算" || len(v.Chat) != 0 {
			t.Fatal("first chunk missing before Chat returned")
		}
		frames(tt)
		if _, ok := tt.Find("预算"); !ok {
			t.Fatalf("first chunk not rendered: %q", tt.Texts())
		}
		a.rebuildMeetingDetail()
		req.OnDelta("已批准")
		if a.mv.detailView.DraftAnswer != "预算已批准" {
			t.Fatal("lost streamed text on rebuild")
		}
		return llm.Response{Text: "预算已批准"}, nil
	}
	a.askMeetingFollowUp(rec.ID, "结果？")
	if v := a.mv.detailView; v.Answering || v.DraftAnswer != "" || len(v.Chat) != 2 || v.Chat[1].Text != "预算已批准" {
		t.Fatal("expected one saved turn and no draft")
	}
	chat = func(req llm.Request) (llm.Response, error) {
		req.OnDelta("partial")
		return llm.Response{}, errors.New("interrupted")
	}
	a.askMeetingFollowUp(rec.ID, "再说说")
	a.openMeetingDetail(rec.ID)
	if v := a.mv.detailView; v.Answering || v.DraftAnswer != "" || len(v.Chat) != 2 {
		t.Fatal("interrupted reply left a draft or saved a partial answer")
	}
	chat = func(req llm.Request) (llm.Response, error) {
		a.closeMeetingDetail()
		req.OnDelta("late")
		return llm.Response{Text: "late"}, nil
	}
	a.askMeetingFollowUp(rec.ID, "More?")
	if a.mv.detail != nil {
		t.Fatal("late reply reopened closed meeting")
	}
}
