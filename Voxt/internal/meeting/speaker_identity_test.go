package meeting

import (
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/speaker"

	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

func TestFinalSpeakerLabelsKeepLiveIdentities(t *testing.T) {
	live := []store.MeetingSegment{
		{Source: store.SegmentSystem, Speaker: "s1", StartMS: 0, EndMS: 2000},
		{Source: store.SegmentSystem, Speaker: "s2", StartMS: 2000, EndMS: 4000},
	}
	final := []Segment{{Speaker: "s2", Start: 0, End: 2 * time.Second}, {Speaker: "s1", Start: 2 * time.Second, End: 4 * time.Second}, {Speaker: "s3", Start: 5 * time.Second, End: 6 * time.Second}}
	keepLiveSpeakers(final, SourceSystem, live, nil)
	if final[0].Speaker != "s1" || final[1].Speaker != "s2" || final[2].Speaker == "s1" || final[2].Speaker == "s2" {
		t.Fatalf("final labels: %+v", final)
	}
}

func TestShortRepliesTakeNoSpeakerNumber(t *testing.T) {
	m := &Manager{id: "t", state: StateRecording, voice: &voiceRun{}, snap: Snapshot{State: StateRecording}}
	// Both captions arrive before their audio scores.
	m.snap.Segments = []Segment{
		{Source: SourceSystem, End: 400 * time.Millisecond},
		{Source: SourceSystem, Start: 400 * time.Millisecond, End: time.Second},
	}
	m.observeVoiceFrames("t", []speaker.Frame{{End: 400 * time.Millisecond, Scores: [8]float32{.95}}})
	if s := m.Current(); s.LiveSpeakers[SourceSystem] != "" || s.Segments[0].Speaker != "" || len(m.acoustic.numbers) != 0 {
		t.Fatalf("400 ms: live=%v line=%q numbers=%v", s.LiveSpeakers, s.Segments[0].Speaker, m.acoustic.numbers)
	}
	m.observeVoiceFrames("t", []speaker.Frame{{Start: 400 * time.Millisecond, End: time.Second, Scores: [8]float32{0, .95}}})
	if s := m.Current(); s.LiveSpeakers[SourceSystem] != "~1" || s.Segments[1].Speaker != "~1" || s.Segments[0].Speaker != "" || len(m.acoustic.numbers) != 1 {
		t.Fatalf("600 ms: live=%v lines=%v numbers=%v", s.LiveSpeakers, s.Segments, m.acoustic.numbers)
	}
}
