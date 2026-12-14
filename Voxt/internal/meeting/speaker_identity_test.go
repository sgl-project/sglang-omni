package meeting

import (
	"testing"
	"time"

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
