package main

import (
	"context"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

type pausedCaptionModel struct {
	*fakeLocal
	started chan context.Context
	release chan struct{}
}

func (p *pausedCaptionModel) LLM(ctx context.Context, id string) (local.Chat, local.Model, error) {
	select {
	case p.started <- ctx:
	default:
	}
	select {
	case <-p.release:
		return p.fakeLocal.LLM(ctx, id)
	case <-ctx.Done():
		return nil, local.Model{}, ctx.Err()
	}
}

func TestSGLiveCancelWhileOpening(t *testing.T) {
	captionTestSpace(t, 2*meeting.DiskMinStartBytes())
	t.Run("before snapshot", func(t *testing.T) { cancelCaptionOpening(t, false) })
	t.Run("after snapshot", func(t *testing.T) { cancelCaptionOpening(t, true) })
}

func cancelCaptionOpening(t *testing.T, delivered bool) {
	p := &pausedCaptionModel{readyLocal(), make(chan context.Context, 1), make(chan struct{})}
	s := newSessionApp(t, "", func(q *settings.Settings) { q.Features.Meeting.TranslateTarget = "zh-Hans" }, p)
	defer close(p.release)
	s.bar.view.Phase = sgliveOpen
	go s.sgliveCaptions(s.bar.start, "show")
	var ctx context.Context
	select {
	case ctx = <-p.started:
	case <-time.After(10 * time.Second):
		t.Fatal("caption startup did not reach the model")
	}
	if delivered {
		s.pump("starting snapshot", func() bool { return s.meetSnap.State == meeting.StateStarting })
	}
	s.sgliveCaptions(s.bar.start, "hide")
	s.pump("cancel while the model is still opening", func() bool { return ctx.Err() != nil && !s.captionStarting })
	if s.meetSnap.State == meeting.StateRecording || s.meetSnap.ID != "" {
		t.Fatal("caption capture survived cancellation")
	}
}

func TestSGLiveReopenCancelledCaptions(t *testing.T) {
	captionTestSpace(t, 2*meeting.DiskMinStartBytes())
	for _, action := range []string{"show", "top", "bottom", "hide again", "stale bar"} {
		t.Run(action, func(t *testing.T) {
			p := &pausedCaptionModel{readyLocal(), make(chan context.Context, 1), make(chan struct{})}
			s := newSessionApp(t, "", func(q *settings.Settings) { q.Features.Meeting.TranslateTarget = "zh-Hans" }, p)
			s.bar.view.Phase = sgliveOpen
			go s.sgliveCaptions(s.bar.start, "show")
			var ctx context.Context
			select {
			case ctx = <-p.started:
			case <-time.After(5 * time.Second):
				close(p.release)
				t.Fatal("model did not start")
			}
			s.pump("starting", func() bool { return s.meetSnap.State == meeting.StateStarting })
			id := s.meetSnap.ID
			s.sgliveCaptions(s.bar.start, "hide")
			select {
			case <-ctx.Done():
			case <-time.After(5 * time.Second):
				close(p.release)
				t.Fatal("hide did not cancel startup")
			}
			switch action {
			case "hide again":
				s.sgliveCaptions(s.bar.start, "show")
				s.sgliveCaptions(s.bar.start, "hide")
			case "stale bar":
				s.sgliveCaptions(s.bar.start, "show")
				s.bar.start++
			default:
				s.sgliveCaptions(s.bar.start, action)
			}
			close(p.release)
			s.pump("latest command", func() bool { return !s.captionStarting })
			if action == "hide again" || action == "stale bar" {
				if s.meetSnap.State != meeting.StateIdle || s.meetMgr.Current().ID != "" {
					t.Fatal("cancelled captions restarted without a live request")
				}
				return
			}
			if action != "show" && s.prefs.Features.Meeting.CaptionsTop != (action == "top") {
				t.Fatal("lost position on restart")
			}
			if s.meetSnap.State != meeting.StateRecording || s.meetSnap.Mode != meeting.ModeSubtitles || s.meetSnap.ID == id {
				t.Fatalf("lost %s after cancelling startup: %s", action, s.meetSnap.State)
			}
			s.sgliveCaptions(s.bar.start, "hide")
		})
	}
}
