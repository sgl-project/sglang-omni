package meeting

import (
	"slices"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

func TestIndependentPauseBoundary(t *testing.T) {
	const rate = asr.SampleRate
	for _, tc := range []struct {
		name                    string
		gapMS, startMS          int
		standard, loud, natural bool
	}{
		{name: "finishes after target", gapMS: 400, startMS: 128000, natural: true},
		{name: "straddles target", gapMS: 400, startMS: 119800, natural: true},
		{name: "long turn", gapMS: 600, startMS: 163000, natural: true},
		{name: "last possible pause", gapMS: 400, startMS: 179600, natural: true},
		{name: "past grace", gapMS: 400, startMS: 181000},
		{name: "quiet", gapMS: 400, startMS: 116000, natural: true},
		{name: "standard", gapMS: 400, startMS: 116000, standard: true},
		{name: "short", gapMS: 380, startMS: 116000},
		{name: "missed speech", gapMS: 400, startMS: 116000, loud: true},
		{name: "too early", gapMS: 400, startMS: 104000},
		{name: "crosses limit", gapMS: 900, startMS: 119600, natural: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			pcm := make([]byte, 200*asr.BytesPerSecond)
			lo, hi := tc.startMS*rate/1000, (tc.startMS+tc.gapMS)*rate/1000
			if tc.loud {
				for i := lo + rate/5; i < lo+rate/5+rate/50; i++ {
					pcm[2*i+1] = 12
				}
			}
			speech := []vad.Segment{{End: lo}, {Start: hi, End: 200 * rate}}
			d := &seqDiarizer{results: []asr.Result{
				{Segments: []asr.SpeakerSegment{{Speaker: "S01", Start: 101 * time.Second, End: 102 * time.Second, Text: "好的"}}},
				{Segments: []asr.SpeakerSegment{{Speaker: "S02", Start: 3 * time.Second, End: 4 * time.Second, Text: "继续讨论"}}},
			}}
			rows, err := diarizeTrack(t.Context(), SourceSystem, d, asr.FileRequest{Lang: "zh"}, rate, pcm, speech, !tc.standard, nil)
			if err != nil || len(d.requests) != 2 || len(rows) != 2 {
				t.Fatalf("requests %d, rows %v: %v", len(d.requests), rows, err)
			}
			end := len(d.requests[0].Audio) / 2
			start := (len(pcm) - len(d.requests[1].Audio)) / 2
			target := 180
			if tc.standard {
				target = 120
			}
			if tc.natural {
				if start < lo || end > hi || end-start != 2*DefaultChunkParams().padSamples() {
					t.Fatalf("join %d..%d outside pause %d..%d", start, end, lo, hi)
				}
			} else if end != target*rate+DefaultChunkParams().padSamples() || start != (target-1)*rate-DefaultChunkParams().padSamples() {
				t.Fatalf("lost hard overlap: %d..%d", start, end)
			}
			if rows[1].Start != asr.Duration(pcm[:2*start], rate)+3*time.Second || rows[1].Text != "继续讨论" {
				t.Fatalf("shifted reply: %+v", rows[1])
			}
		})
	}
}

func TestIndependentPauseRetry(t *testing.T) {
	const rate = 16000
	d := &limitDiarizer{most: 65 * time.Second}
	speech := []vad.Segment{{End: 57*rate - rate/5}, {Start: 57*rate + rate/5, End: 120 * rate}}
	rows, err := diarizeTrack(t.Context(), SourceSystem, d, asr.FileRequest{Lang: "zh"}, rate, make([]byte, 120*rate*2), speech, true, nil)
	if err != nil || !slices.Equal(d.asks, []time.Duration{120 * time.Second, 57 * time.Second, 63 * time.Second}) || len(rows) != 2 || rows[1].Start != 57*time.Second {
		t.Fatalf("retry %v rows %v: %v", d.asks, rows, err)
	}
}

// The next search must follow the previous cut, including when two
// hours of quiet joins have moved the cuts away from the wall clock.
func TestIndependentLongTrackCoverage(t *testing.T) {
	const rate = 1000
	for _, stride := range []int{113 * rate, 164 * rate} {
		const count = 64
		p := DefaultChunkParams()
		p.Rate, p.MaxDur, p.PauseMin = rate, diarizeChunkMax+independentGrace, diarizeChunkMax
		total := count * stride
		pcm := make([]byte, 2*total)
		var speech []vad.Segment
		for i := 0; i < count; i++ {
			speech = append(speech, vad.Segment{Start: i*stride + rate/5, End: (i+1)*stride - rate/5})
		}
		chunks := diarizeChunks(pcm, speech, rate, true)
		if len(chunks) != count {
			t.Fatalf("got %d windows, want %d", len(chunks), count)
		}
		for i, ch := range chunks {
			if ch.Start > speech[i].Start || ch.End < speech[i].End || ch.End-ch.Start > p.maxSamples()+2*p.padSamples() {
				t.Fatalf("window %d: %+v missed speech %+v or exceeded budget", i, ch, speech[i])
			}
			if i > 0 && chunks[i-1].End-ch.Start != 2*p.padSamples() {
				t.Fatalf("window %d: playback gap or unexpected overlap", i)
			}
		}
	}
}

func TestIndependentKeepsFinalTurn(t *testing.T) {
	const rate = asr.SampleRate
	for _, seconds := range []int{121, 130, 135, 155, 179, 180} {
		pcm := make([]byte, seconds*asr.BytesPerSecond)
		chunks := diarizeChunks(pcm, []vad.Segment{{End: seconds * rate}}, rate, true)
		if len(chunks) != 1 || chunks[0] != (Chunk{End: seconds * rate}) {
			t.Fatalf("%d seconds split into %v", seconds, chunks)
		}
	}
}

func TestIndependentContinuousRetryOverlap(t *testing.T) {
	const rate = asr.SampleRate
	d := &limitDiarizer{most: 70 * time.Second}
	rows, err := diarizeTrack(t.Context(), SourceSystem, d, asr.FileRequest{Lang: "zh"}, rate, make([]byte, 130*asr.BytesPerSecond), []vad.Segment{{End: 130 * rate}}, true, nil)
	if err != nil || !slices.Equal(d.asks, []time.Duration{130 * time.Second, 65500 * time.Millisecond, 65500 * time.Millisecond}) || len(rows) != 2 || rows[1].Start != 64500*time.Millisecond {
		t.Fatalf("retry %v rows %v: %v", d.asks, rows, err)
	}
}
