package main

import (
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func captionTestSpace(t *testing.T, free int64) {
	t.Helper()
	old := diskFree
	diskFree = func(string) int64 { return free }
	t.Cleanup(func() { diskFree = old })
}

func TestSGLiveCaptionsLowDisk(t *testing.T) {
	captionTestSpace(t, meeting.DiskMinStartBytes()-1)
	s := newSessionApp(t, "", func(*settings.Settings) {}, readyLocal())
	s.bar.view.Phase = sgliveOpen
	s.sgliveCaptions(s.bar.start, "show")
	s.pump("caption start declined", func() bool { return !s.captionStarting })
	if s.meetingActive() || s.meetMgr.Current().ID != "" || s.notice == nil || !strings.Contains(s.notice.text, "not enough disk space") {
		t.Fatalf("low disk should leave captions off and report the reason: %+v", s.notice)
	}
}

func systemCaptionSession(t *testing.T) *sessionApp {
	t.Helper()
	captionTestSpace(t, 2*meeting.DiskMinStartBytes())
	s := newSessionApp(t, "frame-ms=2", func(p *settings.Settings) {
		m := &p.Features.Meeting
		m.OnlyTranslation, m.CaptionsTop = true, true
		m.TranslateTarget, m.Collapsed, m.NoFinalPass, m.NoAutoSummary = "zh-Hans", true, true, true
	}, withChat(&fakeLocal{ASRP: fakeStreamer{partial: meetingWords, final: meetingWords}}, &fakeChat{text: "你好", texts: []string{"Hello", "你好"}}))
	s.bar.start = 5
	s.bar.view.Phase = sgliveOpen
	return s
}

func TestSGLiveSystemCaptions(t *testing.T) {
	s := systemCaptionSession(t)
	s.sgliveCaptions(4, "show")
	if s.captionStarting {
		t.Fatal("stale bar")
	}
	s.sgliveCaptions(5, "show")
	s.sgliveCaptions(5, "hide")
	s.sgliveCaptions(5, "show")
	s.pump("started", func() bool { return !s.captionStarting })
	s.pump("system captions", func() bool { return len(s.meetSnap.Captions) > 0 && !s.captionStarting })
	if !s.meetSnap.Presenting || s.meetSnap.Mode != meeting.ModeSubtitles || !s.prefs.Features.Meeting.CaptionsTop || s.prefs.Features.Meeting.Collapsed {
		t.Fatal("unexpected caption session")
	}
	s.pump("translation only", func() bool { return len(s.meetOvView.Rows) > 0 })
	if s.meetSnap.Translate != "zh-Hans" || !s.meetOvView.OnlyTranslation || !s.meetOvView.CaptionsTop || s.meetOvView.Rows[0].Text != "你好" {
		t.Fatalf("Voxt preferences not applied: %+v", s.meetOvView)
	}
	id := s.meetSnap.ID
	s.sgliveCaptions(5, "show")
	if s.captionStarting || s.meetSnap.ID != id {
		t.Fatal("duplicate capture")
	}
	if s.sgliveHolds.held() {
		t.Fatal("system captions blocked voice control")
	}
	for _, part := range s.meetSnap.Segments {
		if part.Source != meeting.SourceSystem {
			t.Fatal("non-system audio")
		}
	}
	s.sgliveCaptions(5, "bottom")
	if s.prefs.Features.Meeting.CaptionsTop {
		t.Fatal("did not move")
	}
	s.sgliveCaptions(5, "top")
	if !s.prefs.Features.Meeting.CaptionsTop {
		t.Fatal("did not dock at top")
	}
	s.pump("enough speech to keep", func() bool { return !s.meetMgr.AsksAtEnd() })
	s.sgliveCaptions(5, "hide")
	s.pump("stop", func() bool { return s.meetSnap.State == meeting.StatePaused })
	s.sgliveCaptions(5, "show")
	s.pump("resume", func() bool { return s.meetSnap.State == meeting.StateRecording && s.meetOvPending == "" })
	if s.meetSnap.ID != id {
		t.Fatal("reopening started another recording")
	}
	s.sgliveCaptions(5, "hide")
	s.pump("stop again", func() bool { return s.meetSnap.State == meeting.StatePaused })
}

func TestSGLiveCaptionsLeaveMeetingsAlone(t *testing.T) {
	captionTestSpace(t, 2*meeting.DiskMinStartBytes())
	s := stoppableMeeting(t)
	s.bar.view.Phase = sgliveOpen
	id := s.meetSnap.ID
	for _, op := range []string{"show", "hide", "top", "bottom"} {
		s.sgliveCaptions(s.bar.start, op)
	}
	if s.captionStarting || s.meetSnap.ID != id || s.meetSnap.Presenting || s.meetingStopped() || s.meetSnap.State != meeting.StateRecording {
		t.Fatal("changed a running meeting")
	}
	s.meetingFinish()
}

// The pause completion is posted back to the UI queue. A last hide that
// arrives before it must withdraw a queued resume.
func TestSGLiveCaptionsHideDuringQueuedResume(t *testing.T) {

	s := systemCaptionSession(t)

	s.sgliveCaptions(5, "show")
	s.pump("enough speech", func() bool { return !s.captionStarting && len(s.meetSnap.Segments) > 0 && !s.meetMgr.AsksAtEnd() })
	id := s.meetSnap.ID
	s.sgliveCaptions(5, "hide")
	s.sgliveCaptions(5, "show")
	if s.meetStop.id != id || s.meetStop.ready || s.meetStop.next == nil || s.meetOvPending != meeting.StateRecording {
		t.Fatal("resume was not queued")
	}
	s.sgliveCaptions(5, "hide")
	if s.meetStop.next != nil || s.meetOvPending != "" {
		t.Fatal("last hide left an active resume")
	}
	s.pump("stayed paused", func() bool { return s.meetStop.ready && s.meetSnap.State == meeting.StatePaused })
	s.sgliveCaptions(5, "show")
	s.pump("explicit resume", func() bool { return s.meetSnap.State == meeting.StateRecording && s.meetOvPending == "" })
	if s.meetSnap.ID != id || !s.meetOvView.OnlyTranslation || s.meetSnap.Translate != "zh-Hans" {
		t.Fatal("lost session or translation settings")
	}
	s.sgliveCaptions(5, "hide")
	s.pump("stop", func() bool { return s.meetSnap.State == meeting.StatePaused })
}

func TestSGLiveCaptionsHideAfterResumeDeadline(t *testing.T) {
	s := systemCaptionSession(t)
	s.sgliveCaptions(5, "show")
	s.pump("enough speech", func() bool { return !s.captionStarting && len(s.meetSnap.Segments) > 0 && !s.meetMgr.AsksAtEnd() })
	var expire func()
	s.laterHook = func(d time.Duration, fn func()) {
		if d == meetingResumeFor {
			expire = fn
		}
	}
	s.sgliveCaptions(5, "hide")
	s.sgliveCaptions(5, "show")
	if expire == nil || s.meetOvPending != meeting.StateRecording {
		t.Fatal("no queued resume or timer")
	}
	expire()
	s.sgliveCaptions(5, "hide")
	s.pump("ended", func() bool { return !s.meetingActive() })
	if s.meetOvPending != "" {
		t.Fatal("pending resume after stop")
	}
}

func TestSGLiveShortCaptionsResumeBeforeSaveQuestion(t *testing.T) {
	captionTestSpace(t, 2*meeting.DiskMinStartBytes())
	s := newSessionApp(t, "frame-ms=2", func(p *settings.Settings) { p.Privacy.KeepHistory = false }, readyLocal())
	s.bar.start, s.bar.view.Phase = 5, sgliveOpen
	s.sgliveCaptions(5, "show")
	s.pump("started", func() bool { return !s.captionStarting && s.meetSnap.State == meeting.StateRecording })
	id := s.meetSnap.ID
	if !s.meetMgr.AsksAtEnd() {
		t.Fatal("expected save question")
	}
	s.sgliveCaptions(5, "hide")
	s.pump("paused", func() bool { return s.meetStop.ready && s.meetSnap.State == meeting.StatePaused })
	s.sgliveCaptions(5, "bottom")
	s.pump("resumed", func() bool { return s.meetSnap.State == meeting.StateRecording && s.meetOvPending == "" })
	s.sgliveCaptions(5, "hide")
	s.pump("paused again", func() bool { return s.meetStop.ready })
	s.endStoppedMeeting()
	s.pump("save question", func() bool { return s.meetSnap.State == meeting.StateAsking })
	for _, op := range []string{"hide", "show"} {
		s.sgliveCaptions(5, op)
		if s.captionStarting || s.meetSnap.ID != id || s.meetMgr.Current().State != meeting.StateAsking {
			t.Fatal("changed pending save decision")
		}
	}
}
