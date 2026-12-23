package meeting

import (
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/speaker"
)

func TestConfirmedSpeakerCrossingAndCaptionTail(t *testing.T) {
	m := NewManager(Config{})
	m.id, m.mode, m.state, m.voice = "t", ModeMeeting, StateRecording, &voiceRun{}
	m.snap.State = StateRecording
	const step = 10 * time.Millisecond
	at := time.Duration(0)
	frames := func(n int, score float32) []speaker.Frame {
		out := make([]speaker.Frame, n)
		for i := range out {
			out[i] = speaker.Frame{Start: at, End: at + step, Scores: [8]float32{score}}
			at += step
		}
		return out
	}
	m.observeVoiceFrames("t", frames(299, .95))
	if id := m.acoustic.slots[0]; id != "" {
		t.Fatalf("confirmed before three seconds: %q", id)
	}
	m.observeVoiceFrames("t", frames(1, .95))
	if id := m.Current().LiveSpeakers[SourceSystem]; id != "s1" {
		t.Fatalf("not confirmed at three seconds: %q", id)
	}
	if m.acoustic.slotForRange(0, at+5*time.Millisecond) != 0 || m.acoustic.slotForRange(0, at+step+1) != -1 {
		t.Error("caption tail must not exceed one classifier frame")
	}
	m.observeVoiceFrames("t", frames(20, 0))
	start := at
	batch := frames(70, .95)
	m.observeVoiceFrames("t", append(batch, frames(10, 0)...))
	s := m.Current()
	if s.LiveSpeakers[SourceSystem] != "s1" || s.SpeakerAt != start+600*time.Millisecond {
		t.Fatalf("lost the returning voice before trailing silence: %v at %v", s.LiveSpeakers, s.SpeakerAt)
	}
}
