package main

import (
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// A dictation begun while a meeting records hears the meeting's
// microphone: the helper records one capture.start at a time, and the
// dictation used to end at once with "No sound came from any microphone."
func TestDictationDuringAMeeting(t *testing.T) {
	s := meetingOfWords(t, "we dictate during the meeting")
	s.startMeeting()
	s.pump("the meeting", func() bool { return s.meetSnap.State == meeting.StateRecording })
	tap(s, "transcribe/0", textEditApp)
	s.pump("the dictation", func() bool { return s.sess.State == session.Recording || s.sess.State.Ended() })
	if s.sess.State != session.Recording {
		t.Fatalf("the dictation during the meeting: %s %+v", s.sess.State, s.sess.Problem)
	}
	s.drain(300 * time.Millisecond) // some of the meeting's audio
	tap(s, "transcribe/0", textEditApp)
	s.pump("its end", func() bool { return s.sess.State.Ended() })
	if s.sess.State != session.Done || s.sess.Problem != nil || s.sess.Result == "" || !s.meetingActive() {
		t.Fatalf("the dictation's end: %s %+v, meeting %s", s.sess.State, s.sess.Problem, s.meetSnap.State)
	}
	s.meetingFinish()
	s.pump("the meeting's end", func() bool { return !s.meetingActive() })
}

func TestTaskDuringMeetingLeavesChatFocused(t *testing.T) {
	old := diskFree
	diskFree = func(string) int64 { return meeting.DiskMinStartBytes() + 1 }
	t.Cleanup(func() { diskFree = old })
	s := meetingOfWords(t, "make a list of the agenda items", func(st *settings.Settings) {
		st.Features.TasksOn, st.Features.TaskTold = true, true
		st.Features.Task = settings.Hotkey{Keys: "RightShift", Trigger: settings.TriggerTap}
		st.Features.ReturnFinishes = true
	})
	s.startMeeting()
	s.pump("meeting", func() bool { return s.meetSnap.State == meeting.StateRecording })
	tap(s, hotkey.Task, textEditApp)
	s.pump("task", func() bool { return s.sess.State == session.Recording || s.sess.State.Ended() })
	if !s.sess.Task || s.sess.State != session.Recording || s.returnFinishes() || s.panel.keyed {
		t.Fatalf("task %s, focus %v, Return %v", s.sess.State, s.panel.keyed, s.returnFinishes())
	}
	s.pump("meeting microphone", func() bool {
		return s.sess.LevelCount >= 8 && (len(s.meetSnap.Live) > 0 || len(s.meetSnap.Segments) > 0)
	})
	tap(s, hotkey.Task, textEditApp)
	s.pump("task draft", func() bool { return s.sess.State.Ended() })
	if s.tasksUI.draft == "" || s.panel.keyed || !s.panelVisible() || !s.meetingActive() {
		t.Fatalf("task %s, focus %v, problem %v", s.sess.State, s.panel.keyed, s.sess.Problem)
	}
	s.meetingFinish()
	s.pump("meeting ends", func() bool { return !s.meetingActive() })
}
