package meeting

import (
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

func TestPlainRetranscriptionUsesOnlyOneConfirmedCoveringTurn(t *testing.T) {
	old := []store.MeetingSegment{
		{Source: store.SegmentMic, Speaker: "me", EndMS: 9000, Final: true},
		{Source: store.SegmentSystem, Speaker: "s7", EndMS: 4000, Text: "old", Final: true},
		{Source: store.SegmentSystem, Speaker: "s2", StartMS: 4000, EndMS: 6000, Final: true},
		{Source: store.SegmentSystem, Speaker: "s3", StartMS: 5500, EndMS: 6100, Final: true},
		{Source: store.SegmentSystem, Speaker: "~4", StartMS: 6100, EndMS: 7000, Final: true},
		{Source: store.SegmentSystem, Speaker: "s5", StartMS: 7000, EndMS: 8000},
	}
	for _, tc := range []struct {
		start, end time.Duration
		want       string
	}{
		{0, 4000, "s7"}, {4000, 4500, "s2"}, {0, 499, ""},
		{3900, 4500, ""}, {5000, 6000, ""}, {6100, 7000, ""},
		{7000, 8000, ""}, {8000, 9000, ""},
	} {
		line := Segment{Source: SourceSystem, Start: tc.start * time.Millisecond, End: tc.end * time.Millisecond, Text: "new", Translation: "新", Final: true}
		got := []Segment{line}
		keepLiveSpeakers(got, SourceSystem, old, map[string]string{"s7": "Pat"})
		line.Speaker = tc.want
		if got[0] != line {
			t.Errorf("got %+v, want %+v", got[0], line)
		}
	}
}
