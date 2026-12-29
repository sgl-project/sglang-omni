package main

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func TestSGLiveSystemCaptions(t *testing.T) {
	s := newSessionApp(t, "frame-ms=2", func(p *settings.Settings) {
		m := &p.Features.Meeting
		m.OnlyTranslation, m.CaptionsTop = true, true
		m.TranslateTarget, m.Collapsed, m.NoFinalPass, m.NoAutoSummary = "zh-Hans", true, true, true
	}, withChat(&fakeLocal{ASRP: fakeStreamer{partial: meetingWords, final: meetingWords}}, &fakeChat{text: "你好", texts: []string{"Hello", "你好"}}))
	s.bar.start = 5
	s.bar.view.Phase = sgliveOpen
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
