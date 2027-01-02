package main

import (
	"testing"
	"time"

	"github.com/hehehai/actnowkit/sounds"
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

// Translate and Rewrite also hear the meeting's microphone during a meeting
// and deliver their answer card to the target app without ending the meeting.
func TestVoiceFeaturesDuringAMeeting(t *testing.T) {
	for _, tc := range []struct{ name, binding, chat, result string }{
		{name: "translate", binding: "translate/0", chat: "你好", result: "你好"},
		{name: "rewrite", binding: "rewrite/0", chat: `{"title":"Short","content":"Shorter"}`, result: "Shorter"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			chat := &fakeChat{text: tc.chat}
			model := &streamAndFile{
				fakeStreamer: fakeStreamer{final: "we speak during this meeting", partial: "we speak during this meeting"},
				file:         &fakeTranscriptions{text: "we speak during this meeting"},
			}
			svc := withChat(&fakeLocal{ASRP: model}, chat)
			s := newSessionApp(t, "", func(st *settings.Settings) {
				st.Features.Meeting.NoFinalPass, st.Features.Meeting.NoAutoSummary = true, true
				st.Features.Translate.Target = "zh-Hans"
				st.Features.Translate.ShowCard = true
				st.Features.Rewrite.ShowCard = true
			}, svc)
			useTestSounds(t, s.app)
			s.playSound = func(sounds.Target) {}
			s.startMeeting()
			s.pump("the meeting", func() bool { return s.meetSnap.State == meeting.StateRecording })
			tap(s, tc.binding, textEditApp)
			s.pump("the voice entry", func() bool { return s.sess.State == session.Recording || s.sess.State.Ended() })
			if s.sess.State != session.Recording {
				t.Fatalf("%s during the meeting: %s %+v", tc.name, s.sess.State, s.sess.Problem)
			}
			s.drain(400 * time.Millisecond)
			tap(s, tc.binding, textEditApp)
			s.pump("its end", func() bool { return s.sess.State.Ended() })
			if s.sess.State != session.Done || s.sess.Problem != nil || s.sess.Result != tc.result || !s.meetingActive() {
				t.Fatalf("%s's end: %s %+v, meeting %s", tc.name, s.sess.State, s.sess.Problem, s.meetSnap.State)
			}
			s.insertAnswer()
			s.pump("the result's insertion", func() bool { return len(s.pasted()) > 0 })
			if p := s.pasted(); len(p) != 1 || p[0].Text != tc.result {
				t.Fatalf("%s's result did not reach the target app: %+v", tc.name, p)
			}
			s.meetingFinish()
			s.pump("the meeting's end", func() bool { return !s.meetingActive() })
		})
	}
}

func TestTaskDuringMeetingLeavesChatFocused(t *testing.T) {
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
