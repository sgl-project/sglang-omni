package main

import (
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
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
