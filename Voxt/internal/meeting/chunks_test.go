package meeting

import (
	"context"
	"slices"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

func rateSamples(d time.Duration) int {
	return int(d.Seconds() * float64(asr.SampleRate))
}

func TestPlanChunksMaxDuration(t *testing.T) {
	total := rateSamples(130 * time.Second)
	speech := []vad.Segment{{Start: 0, End: total}}
	p := DefaultChunkParams()
	ch := PlanChunks(speech, total, p)
	if len(ch) < 2 {
		t.Fatalf("want multiple chunks, got %d", len(ch))
	}
	max := p.maxSamples()
	for i, c := range ch {
		inner := c.End - c.Start
		if inner > max+2*p.padSamples() {
			t.Fatalf("chunk %d span %d > max %d", i, inner, max+2*p.padSamples())
		}
	}
}

// A whole minute of continuous speech stays one request: every request has a
// fixed latency floor, so short caps tax pause-poor audio once per cap.
func TestPlanChunksMeetingMinuteStaysOneRequest(t *testing.T) {
	total := rateSamples(50 * time.Second)
	speech := []vad.Segment{{Start: 0, End: total}}
	p := DefaultChunkParams()
	if ch := PlanChunks(speech, total, p); len(ch) != 1 {
		t.Fatalf("50 s of speech became %d requests", len(ch))
	}
}

func TestPlanChunksCutsAtLongPause(t *testing.T) {
	rate := asr.SampleRate
	pause := rateSamples(900 * time.Millisecond)
	aEnd := rateSamples(10 * time.Second)
	bStart := aEnd + pause
	bEnd := bStart + rateSamples(10*time.Second)
	speech := []vad.Segment{{Start: 0, End: aEnd}, {Start: bStart, End: bEnd}}
	p := DefaultChunkParams()
	ch := PlanChunks(speech, bEnd, p)
	if len(ch) != 2 {
		t.Fatalf("want 2 chunks at pause, got %d", len(ch))
	}
	if ch[0].End > bStart+p.padSamples()+rate/10 {
		t.Fatalf("first chunk end %d not before pause", ch[0].End)
	}
	_ = rate
}

func TestPlanChunksHardOverlap(t *testing.T) {
	total := rateSamples(130 * time.Second)
	speech := []vad.Segment{{Start: 0, End: total}}
	p := DefaultChunkParams()
	ch := PlanChunks(speech, total, p)
	if len(ch) < 2 {
		t.Fatal("want hard-cut chunks")
	}
	overlap := p.overlapSamples()
	for i := 1; i < len(ch); i++ {
		if ch[i-1].End-ch[i].Start < overlap {
			t.Fatalf("missing overlap between %d and %d", i-1, i)
		}
	}
}

func TestPlanChunksCapMaxDuration(t *testing.T) {
	total := rateSamples(40 * time.Second)
	speech := []vad.Segment{{Start: 0, End: total}}
	p := DefaultChunkParams()
	p.CapMaxDur = 15 * time.Second
	ch := PlanChunks(speech, total, p)
	cap := int(15 * float64(asr.SampleRate))
	for _, c := range ch {
		if c.End-c.Start > cap+2*p.padSamples()+1 {
			t.Fatalf("chunk %d-%d longer than cap", c.Start, c.End)
		}
	}
}

func TestPlanChunksMergesShort(t *testing.T) {
	short := rateSamples(300 * time.Millisecond)
	long := rateSamples(5 * time.Second)
	speech := []vad.Segment{
		{Start: 0, End: long},
		{Start: long + rateSamples(2*time.Second), End: long + rateSamples(2*time.Second) + short},
	}
	total := speech[len(speech)-1].End
	p := DefaultChunkParams()
	ch := PlanChunks(speech, total, p)
	for _, c := range ch {
		if c.End-c.Start < p.minSamples() && len(ch) > 1 {
			t.Fatalf("short chunk %d-%d not merged", c.Start, c.End)
		}
	}
}

// TestPlanChunksKeepsAShortReplyAfterALongSilence: a word said long after the
// last sentence is a request of its own: joined to it, the request would hold
// the silence between them and be longer than the model takes.
func TestPlanChunksKeepsAShortReplyAfterALongSilence(t *testing.T) {
	second := asr.SampleRate
	p := DefaultChunkParams()
	p.CapMaxDur = 30 * time.Second
	limit := p.maxSamples() + 2*p.padSamples()
	for _, tc := range []struct {
		name   string
		speech []vad.Segment
		want   int
	}{
		{"at the end", []vad.Segment{{Start: 0, End: 5 * second}, {Start: 600 * second, End: 600*second + second/5}}, 2},
		{"between sentences", []vad.Segment{{Start: 0, End: 5 * second}, {Start: 600 * second, End: 600*second + second/5}, {Start: 900 * second, End: 905 * second}}, 3},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ch := PlanChunks(tc.speech, tc.speech[len(tc.speech)-1].End, p)
			if len(ch) != tc.want {
				t.Errorf("%d requests, want %d", len(ch), tc.want)
			}
			for _, c := range ch {
				if c.End-c.Start > limit {
					t.Errorf("a request of %d s, more than the model takes", (c.End-c.Start)/second)
				}
			}
		})
	}
}

func TestDedupeOverlapText(t *testing.T) {
	got := DedupeOverlapText("we discussed the plan", "the plan for next week")
	if got != "for next week" {
		t.Fatalf("got %q", got)
	}
}

// linesASR answers each request with its next text.
type linesASR struct{ texts []string }

func (f *linesASR) Caps() asr.Caps { return asr.Caps{File: true} }

func (f *linesASR) Transcribe(context.Context, asr.FileRequest) (asr.Result, error) {
	text := f.texts[0]
	f.texts = f.texts[1:]
	return asr.Result{Text: text}, nil
}

// TestFinalPassKeepsARepeatedReply: the same reply said again after a pause
// is a line of its own; only chunks that share audio (a hard cut) can have
// recognised the same words twice.
func TestFinalPassKeepsARepeatedReply(t *testing.T) {
	second := asr.SampleRate
	p := DefaultChunkParams()
	p.MaxDur = 4 * time.Second
	for _, tc := range []struct {
		name        string
		speech      []vad.Segment
		texts, want []string
	}{
		{"said twice", []vad.Segment{{Start: 0, End: second}, {Start: 10 * second, End: 11 * second}},
			[]string{"好的。", "好的。"}, []string{"好的。", "好的。"}},
		{"next line starts with the last word", []vad.Segment{{Start: 0, End: second}, {Start: 3 * second, End: 5 * second}},
			[]string{"we have a plan", "plan B is cheaper"}, []string{"we have a plan", "plan B is cheaper"}},
		{"cut inside speech", []vad.Segment{{Start: 0, End: 6 * second}},
			[]string{"we discussed the plan", "the plan for next week"}, []string{"we discussed the plan", "for next week"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			total := tc.speech[len(tc.speech)-1].End
			segs, err := transcribeChunks(context.Background(), SourceMic, &linesASR{texts: tc.texts}, asr.FileRequest{}, second, make([]byte, total*2), PlanChunks(tc.speech, total, p), nil)
			if err != nil {
				t.Fatal(err)
			}
			var got []string
			for _, s := range segs {
				got = append(got, s.Text)
			}
			if !slices.Equal(got, tc.want) {
				t.Fatalf("lines %q, want %q", got, tc.want)
			}
		})
	}
}
