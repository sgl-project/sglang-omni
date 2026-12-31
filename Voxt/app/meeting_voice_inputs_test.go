package main

import (
	"encoding/json"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"testing"
)

func TestMeetingMarksPersonalInputWindows(t *testing.T) {
	oldFree := diskFree
	diskFree = func(string) int64 { return 2 * meeting.DiskMinStartBytes() }
	t.Cleanup(func() { diskFree = oldFree })
	s := meetingOfWords(t, "we are ready for the next agenda item", func(st *settings.Settings) {
		st.Features.TasksOn, st.Features.TaskTold = true, true
		st.Features.Task = settings.Hotkey{Keys: "RightShift", Trigger: settings.TriggerTap}
	})
	s.startMeeting()
	s.pump("meeting", func() bool { return s.meetSnap.State == meeting.StateRecording })
	for _, key := range []string{"transcribe/0", hotkey.Task} {
		was := s.sess.ID
		tap(s, key, textEditApp)
		s.pump("personal microphone input", func() bool { return s.sess.ID != was && s.sess.State == session.Recording && s.sess.LevelCount >= 8 })
		tap(s, key, textEditApp)
		s.pump("personal session finished", func() bool { return s.sess.State.Ended() })
		if s.sess.State != session.Done || s.meetSnap.State != meeting.StateRecording {
			t.Fatalf("%s ended %s, meeting %s", key, s.sess.State, s.meetSnap.State)
		}
	}
	s.meetingFinish()
	s.pump("saved", func() bool { return !s.meetingActive() })
	rows := meetingRows(t, s)
	if len(rows) != 1 {
		t.Fatalf("saved meetings: %d", len(rows))
	}
	var spans [][2]int64
	if err := json.Unmarshal([]byte(rows[0].VoiceInputs), &spans); err != nil || len(spans) != 2 || spans[0][1] > spans[1][0] || spans[0][1] <= spans[0][0] || spans[1][1] <= spans[1][0] {
		t.Fatalf("input windows %v, error %v", spans, err)
	}
}
