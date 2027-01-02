package meeting

import (
	"context"
	"fmt"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

// seqDiarizer answers with results per request and records the requests.
type seqDiarizer struct {
	mu       sync.Mutex
	results  []asr.Result
	requests []asr.FileRequest
}

func (f *seqDiarizer) Caps() asr.Caps { return asr.Caps{File: true} }

func (f *seqDiarizer) Diarize(_ context.Context, req asr.FileRequest) (asr.Result, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.requests = append(f.requests, req)
	return f.results[len(f.requests)-1], nil
}

// A long track goes to MTD in chunks (a dictation slips in between), the
// later requests carry the last labeled lines (a voice keeps its number
// across the boundary), and the segments are offset to their chunk.
func TestDiarizeTrackChunksAndCarriesSpeakers(t *testing.T) {
	d := &seqDiarizer{results: []asr.Result{
		{Segments: []asr.SpeakerSegment{{Start: 0, End: time.Second, Speaker: "S01", Text: "hello team"}}},
		{Segments: []asr.SpeakerSegment{{Start: time.Second, End: 2 * time.Second, Speaker: "S01", Text: "still me"}}},
	}}
	rate := asr.SampleRate
	pcm := make([]byte, rate*200*2) // 200 s
	speech := []vad.Segment{{Start: 0, End: rate * 200}}
	segs, err := diarizeTrack(context.Background(), SourceSystem, d, asr.FileRequest{}, rate, pcm, speech, false, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(d.requests) != 2 {
		t.Fatalf("%d requests, want one per chunk", len(d.requests))
	}
	first, second := d.requests[0], d.requests[1]
	if first.Prompt != mossPrompt {
		t.Errorf("the first request's prompt %q", first.Prompt)
	}
	if !strings.Contains(second.Prompt, mossPrompt) || !strings.Contains(second.Prompt, "earlier part") || !strings.Contains(second.Prompt, "[S01] hello team") {
		t.Errorf("the second request's prompt carries nothing over: %q", second.Prompt)
	}
	if len(first.Audio) >= len(pcm) || len(second.Audio) >= len(pcm) || len(first.Audio)+len(second.Audio) < len(pcm) {
		t.Errorf("chunk sizes %d, %d of %d", len(first.Audio)/2/rate, len(second.Audio)/2/rate, len(pcm)/2/rate)
	}
	if len(segs) != 2 || segs[0].Text != "hello team" || segs[1].Text != "still me" {
		t.Fatalf("segments %+v", segs)
	}
	if segs[0].Start != 0 || segs[1].Start < 119*time.Second || segs[1].Start > 122*time.Second {
		t.Errorf("offsets %v, %v", segs[0].Start, segs[1].Start)
	}
	if segs[0].Speaker != "s1" || segs[1].Speaker != "s1" {
		t.Errorf("speakers %+v, %+v", segs[0].Speaker, segs[1].Speaker)
	}
}

// A hard cut starts the next chunk inside audio the previous chunk
// returned: its repeat of the lines there is dropped, not transcribed
// twice, and a line straddling the cut keeps only its new words.
func TestDiarizeTrackDropsOverlapRepeat(t *testing.T) {
	d := &seqDiarizer{results: []asr.Result{
		{Segments: []asr.SpeakerSegment{
			{Start: 0, End: time.Second, Speaker: "S01", Text: "hello team"},
			{Start: 119 * time.Second, End: 120 * time.Second, Speaker: "S01", Text: "ship it today"},
		}},
		{Segments: []asr.SpeakerSegment{
			{Start: 100 * time.Millisecond, End: 1100 * time.Millisecond, Speaker: "S01", Text: "ship it today"},
			{Start: 2 * time.Second, End: 3 * time.Second, Speaker: "S01", Text: "and tomorrow too"},
		}},
	}}
	rate := asr.SampleRate
	pcm := make([]byte, rate*200*2) // 200 s
	speech := []vad.Segment{{Start: 0, End: rate * 200}}
	segs, err := diarizeTrack(context.Background(), SourceSystem, d, asr.FileRequest{}, rate, pcm, speech, false, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(segs) != 3 {
		t.Fatalf("segments %+v", segs)
	}
	if segs[1].Text != "ship it today" || segs[2].Text != "and tomorrow too" {
		t.Errorf("segments %+v", segs)
	}
}

// The model can number a voice again in a later chunk: the repeated line
// in the overlap anchors the new number to the earlier speaker instead of
// merging two voices into one, and the carry shows the earlier numbers.
func TestDiarizeTrackAnchorsRenumberedSpeaker(t *testing.T) {
	d := &seqDiarizer{results: []asr.Result{
		{Segments: []asr.SpeakerSegment{
			{Start: 0, End: time.Second, Speaker: "S01", Text: "hello team"},
			{Start: 119 * time.Second, End: 120 * time.Second, Speaker: "S02", Text: "good point let us ship it"},
		}},
		{Segments: []asr.SpeakerSegment{
			// the overlap re-transcribed, with the second voice renumbered S01
			{Start: 100 * time.Millisecond, End: 1100 * time.Millisecond, Speaker: "S01", Text: "good point let us ship it"},
			{Start: 2 * time.Second, End: 3 * time.Second, Speaker: "S01", Text: "next steps now"},
		}},
	}}
	rate := asr.SampleRate
	pcm := make([]byte, rate*200*2) // 200 s
	speech := []vad.Segment{{Start: 0, End: rate * 200}}
	segs, err := diarizeTrack(context.Background(), SourceSystem, d, asr.FileRequest{}, rate, pcm, speech, false, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(segs) != 3 {
		t.Fatalf("segments %+v", segs)
	}
	if segs[1].Speaker != "s2" || segs[2].Speaker != "s2" || segs[2].Text != "next steps now" {
		t.Errorf("segments %+v", segs)
	}
	if !strings.Contains(d.requests[1].Prompt, "[S02] good point let us ship it") {
		t.Errorf("the second request's prompt: %q", d.requests[1].Prompt)
	}
}

func TestAnchorSpeakersSkipsPunctuationHistory(t *testing.T) {
	tail := []labeledLine{{words: echoWords("..."), speaker: "s2", end: time.Second}}
	parts := []asr.SpeakerSegment{{End: time.Second, Speaker: "S01", Text: "你好"}}
	if anchors := anchorSpeakers(parts, 0, time.Second, tail); len(anchors) != 0 {
		t.Fatalf("punctuation anchored an unrelated speaker: %v", anchors)
	}
}

func TestDiarizeTrackKeepsDisplacedVoiceDistinct(t *testing.T) {
	var first strings.Builder
	for i := range 350 {
		first.WriteRune('一' + rune(i))
	}
	first.WriteString(" Voxt 🎧")
	d := &seqDiarizer{results: []asr.Result{
		{Segments: []asr.SpeakerSegment{
			{End: time.Second, Speaker: "S01", Text: first.String()},
			{Start: 119 * time.Second, End: 120 * time.Second, Speaker: "S02", Text: "review tomorrow"},
		}},
		{Segments: []asr.SpeakerSegment{
			{End: time.Second, Speaker: "S01", Text: "review tomorrow"},
			{Start: 2 * time.Second, End: 3 * time.Second, Speaker: "S02", Text: "what time"},
			{Start: 4 * time.Second, End: 5 * time.Second, Speaker: "S01", Text: "at nine"},
			{Start: 6 * time.Second, End: 7 * time.Second, Speaker: "S03", Text: "sounds good"},
			{Start: 8 * time.Second, End: 9 * time.Second, Speaker: "S02", Text: "see you there"},
		}},
		{},
	}}
	rate := asr.SampleRate
	segs, err := diarizeTrack(context.Background(), SourceSystem, d, asr.FileRequest{}, rate,
		make([]byte, rate*300*2), []vad.Segment{{End: rate * 300}}, false, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(segs) != 6 || segs[2].Speaker != "s4" || segs[3].Speaker != "s2" ||
		segs[4].Speaker != "s3" || segs[5].Speaker != "s4" {
		t.Fatalf("partial anchor merged voices: %+v", segs)
	}
	if len(d.requests) != 3 {
		t.Fatalf("got %d requests, want 3", len(d.requests))
	}
	want := []rune(first.String() + "\n[S02] review tomorrow\n")
	if !strings.HasSuffix(d.requests[1].Prompt, "labels:\n"+string(want[len(want)-300:])) {
		t.Fatal("wrong 300-character context")
	}
	if !strings.HasSuffix(d.requests[2].Prompt, "labels:\n[S04] what time\n[S02] at nine\n[S03] sounds good\n[S04] see you there\n") {
		t.Fatalf("inconsistent carry: %q", d.requests[2].Prompt)
	}
}

func TestDiarizeTrackAnchorsOnlyTheRepeatedAudio(t *testing.T) {
	const ms = time.Millisecond
	// The next request starts at 118.88 s and repeats [119, 119.5).
	for _, tc := range []struct {
		name       string
		start, end time.Duration
		another    bool
		want       string
	}{
		{"earlier in the meeting", 10 * time.Second, 11 * time.Second, false, "s1"},
		{"touches start", 118900 * ms, 119000 * ms, false, "s1"},
		{"touches end", 119500 * ms, 120000 * ms, false, "s1"},
		{"clipped prefix", 118900 * ms, 119300 * ms, false, "s2"},
		{"old match and actual repeat", 10 * time.Second, 11 * time.Second, true, "s3"},
		{"two speakers overlap", 119000 * ms, 119500 * ms, true, "s4"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			prior := []asr.SpeakerSegment{
				{Speaker: "S02", Start: tc.start, End: tc.end, Text: "sounds good to me"},
			}
			if tc.another {
				prior = append(prior, asr.SpeakerSegment{Speaker: "S03", Start: 119 * time.Second, End: 120 * time.Second, Text: "sounds good"})
			}
			d := &seqDiarizer{results: []asr.Result{
				{Segments: prior},
				{Segments: []asr.SpeakerSegment{
					{Speaker: "S01", Start: 120 * ms, End: 620 * ms, Text: "sounds good"},
					{Speaker: "S01", Start: 2 * time.Second, End: 3 * time.Second, Text: "next steps"},
				}},
			}}
			rate := asr.SampleRate
			segs, err := diarizeTrack(context.Background(), SourceSystem, d, asr.FileRequest{}, rate,
				make([]byte, rate*130*2), []vad.Segment{{End: rate * 130}}, false, nil)
			if err != nil || len(segs) != len(prior)+1 {
				t.Fatalf("got %d segments: %v", len(segs), err)
			}
			if last := segs[len(prior)]; last.Speaker != tc.want || last.Text != "next steps" || last.Start != 120880*ms {
				t.Fatalf("got %+v, want %s at 120.88s", last, tc.want)
			}
		})
	}
}

func TestSpeakerAnchorsRequireOneToOneEvidence(t *testing.T) {
	tail := []labeledLine{
		{words: echoWords("first line"), speaker: "s1", end: time.Second},
		{words: echoWords("second line"), speaker: "s2", end: time.Second},
		{words: echoWords("sounds good"), speaker: "s1", end: time.Second},
		{words: echoWords("sounds good"), speaker: "s2", end: time.Second},
	}
	for _, tc := range []struct {
		name, second, words, firstID, secondID string
	}{
		{"swap", "S02", "first line", "s2", "s1"},
		{"same claim", "S02", "second line", "s3", "s4"},
		{"two prior voices said the same words", "S02", "sounds good", "s2", "s3"},
		{"conflicting repeats", "S1", "first line", "s3", ""},
		{"invalid label", "S00", "second line", "s2", ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			parts := []asr.SpeakerSegment{
				{Speaker: "S01", End: time.Second, Text: "second line"},
				{Speaker: tc.second, End: time.Second, Text: tc.words},
			}
			if got := anchorSpeakers(parts, time.Second, time.Second, tail); len(got) != 0 {
				t.Fatalf("matched without audio overlap: %v", got)
			}
			anchors := anchorSpeakers(parts, 0, time.Second, tail)
			separateSpeakerAnchors(parts, anchors, map[string]bool{"s1": true, "s2": true})
			if anchors["s1"] != tc.firstID || anchors["s2"] != tc.secondID || anchors[""] != "" {
				t.Fatalf("unexpected mapping: %v", anchors)
			}
		})
	}
}

// Pauses shorter than a chunk do not start a new MTD request: speech
// packs into chunks up to the cap, so a pause-rich track's request count
// follows its length, not its pause count.
func TestDiarizeTrackPacksPausesToTheCap(t *testing.T) {
	rate := asr.SampleRate
	pcm := make([]byte, rate*300*2) // 300 s
	var speech []vad.Segment
	for start := 0; start+10 <= 300; start += 12 {
		speech = append(speech, vad.Segment{Start: start * rate, End: (start + 10) * rate})
	}
	d := &seqDiarizer{}
	for len(d.results) < len(speech) {
		d.results = append(d.results, asr.Result{Segments: []asr.SpeakerSegment{{End: time.Second, Speaker: "S01", Text: "hi"}}})
	}
	if _, err := diarizeTrack(context.Background(), SourceSystem, d, asr.FileRequest{}, rate, pcm, speech, false, nil); err != nil {
		t.Fatal(err)
	}
	if len(d.requests) != 3 {
		t.Errorf("%d requests for 300 s of pause-rich speech, want 3 (one per %v, not one per pause)", len(d.requests), diarizeChunkMax)
	}
}

// Speaker numbers past S04 keep their number (an import can have more
// voices than a call's other side).
func TestMTDSpeakerNumbers(t *testing.T) {
	for in, want := range map[string]string{"S01": "s1", "S4": "s4", "S05": "s5", "S12": "s12", "S00": "", "Sx": "", "me": ""} {
		if got := mtdSpeaker(in); got != want {
			t.Errorf("mtdSpeaker(%q) = %q, want %q", in, got, want)
		}
	}
	for id, want := range map[string]string{"s5": "Speaker 5", "s11": "Speaker 11", "~3": "Speaker 3", "": "Them", "s+5": "s+5", "s0": "s0", "s01": "s01"} {
		if got := SpeakerLabel(id, nil); got != want {
			t.Errorf("SpeakerLabel(%q) = %q, want %q", id, got, want)
		}
	}
}

// The final pass applies the same repetition guard as live captions: a
// hallucinated phrase cannot reach correction or summary as a long loop.
func TestFinalPassCollapsesRepeatedText(t *testing.T) {
	repeated := "Mm. " + strings.Repeat("Mm. ", 20)
	rate := asr.SampleRate
	segments, err := transcribeChunks(context.Background(), SourceMic, &chineseFileASR{text: repeated}, asr.FileRequest{}, rate, make([]byte, rate*2), []Chunk{{Start: 0, End: rate}}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(segments) != 1 || segments[0].Text != "Mm." {
		t.Fatalf("plain final pass kept the loop: %+v", segments)
	}

	d := &seqDiarizer{results: []asr.Result{
		{Segments: []asr.SpeakerSegment{
			{Start: 0, End: time.Second, Speaker: "S01", Text: repeated},
		}},
	}}
	segments, err = diarizeTrack(context.Background(), SourceSystem, d, asr.FileRequest{}, rate, make([]byte, rate*2), []vad.Segment{{Start: 0, End: rate}}, false, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(segments) != 1 || segments[0].Text != "Mm." || segments[0].Speaker != "s1" {
		t.Fatalf("diarized final pass kept the loop or changed its speaker: %+v", segments)
	}
}

func TestUnlabeledDiarizerFallback(t *testing.T) {
	rate := asr.SampleRate
	for _, tc := range []struct{ name, text, want string }{
		{"unlabeled loop", strings.Repeat("Mm. ", 21), "Mm."},
		{"unlabeled ordinary text", "Mm. Thanks.", "Mm. Thanks."},
		{"unlabeled blank text", " \n", ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d := &seqDiarizer{results: []asr.Result{{Text: tc.text}}}
			segments, err := diarizeTrack(context.Background(), SourceSystem, d, asr.FileRequest{}, rate, make([]byte, rate*2), []vad.Segment{{Start: 0, End: rate}}, false, nil)
			if err != nil {
				t.Fatal(err)
			}
			if tc.want == "" {
				if len(segments) != 0 {
					t.Fatalf("blank unlabeled text produced segments: %+v", segments)
				}
				return
			}
			if len(segments) != 1 || segments[0].Text != tc.want || segments[0].Speaker != "" {
				t.Fatalf("unlabeled final pass returned %+v, want one %q segment without a speaker", segments, tc.want)
			}
		})
	}
}

// limitDiarizer answers each request with one line at its start, and
// refuses audio longer than most as running past the token budget.
type limitDiarizer struct {
	most time.Duration
	asks []time.Duration
}

func (f *limitDiarizer) Caps() asr.Caps { return asr.Caps{File: true} }

func (f *limitDiarizer) Diarize(_ context.Context, req asr.FileRequest) (asr.Result, error) {
	d := asr.Duration(req.Audio, 16000)
	f.asks = append(f.asks, d)
	res := asr.Result{Segments: []asr.SpeakerSegment{{Start: 0, End: time.Second, Speaker: "S01", Text: fmt.Sprintf("line %d", len(f.asks))}}}
	if d > f.most { // with what it wrote before the cut, as omni's Diarize
		return res, &asr.Error{Kind: asr.KindServer, Code: asr.CodeTokenLimit, Detail: "speaker diarization reached the token limit"}
	}
	return res, nil
}

// TestDiarizeTrackHalvesAChunkPastItsBudget: one two-minute chunk whose
// answer ran past the token budget failed an hour's meeting ("speaker
// diarization reached the token limit"). Its halves are asked instead.
func TestDiarizeTrackHalvesAChunkPastItsBudget(t *testing.T) {
	const rate = 16000
	d := &limitDiarizer{most: 40 * time.Second}
	pcm := make([]byte, rate*2*120)
	var progress []float64
	segs, err := diarizeTrack(context.Background(), SourceSystem, d, asr.FileRequest{}, rate, pcm, []vad.Segment{{Start: 0, End: rate * 120}}, false, func(p float64) { progress = append(progress, p) })
	if err != nil {
		t.Fatalf("asked %v: %v", d.asks, err)
	}
	// The halves add chunks: the progress still only goes forward.
	if !slices.IsSorted(progress) || progress[len(progress)-1] != 1 {
		t.Errorf("progress %v, want it rising to 1", progress)
	}
	if len(segs) != 4 || segs[3].Start != 90*time.Second {
		t.Errorf("segments %+v, want one from each quarter of the chunk (asked %v)", segs, d.asks)
	}
	// 12-19: after the halving, a 55-minute meeting still lost its whole
	// transcript to one piece. A piece too short to halve keeps its cut answer.
	d = &limitDiarizer{most: time.Second}
	segs, err = diarizeTrack(context.Background(), SourceSystem, d, asr.FileRequest{}, rate, pcm, []vad.Segment{{Start: 0, End: rate * 120}}, false, nil)
	if err != nil || len(segs) != 8 || segs[7].Start != 105*time.Second {
		t.Errorf("segments %+v, %v: want the cut answer of each 15 s piece (asked %v)", segs, err, d.asks)
	}
}

// 12-20: a system track that held only notification chimes came back as one
// invented sentence on 17 lines. A real exchange of the same short reply stays.
func TestDiarizeTrackDropsOneLineRepeated(t *testing.T) {
	const rate = 16000
	line := func(n int, text string) asr.Result {
		var res asr.Result
		for i := range n {
			res.Segments = append(res.Segments, asr.SpeakerSegment{
				Speaker: fmt.Sprintf("S%02d", i%2+1), Text: text,
				Start: time.Duration(i) * 5 * time.Second, End: time.Duration(i+1) * 5 * time.Second,
			})
		}
		return res
	}
	for _, tc := range []struct {
		name string
		res  asr.Result
		want int
	}{
		{"an invented sentence on every line", line(17, "Hi, I'm here to help you with your audio file."), 0},
		{"two people agreeing", line(2, "Sounds good."), 2},
	} {
		d := &seqDiarizer{results: []asr.Result{tc.res}}
		segs, err := diarizeTrack(context.Background(), SourceSystem, d, asr.FileRequest{}, rate, make([]byte, rate*2*90), []vad.Segment{{Start: 0, End: rate * 90}}, false, nil)
		if err != nil || len(segs) != tc.want {
			t.Errorf("%s: %d segments, %v; want %d", tc.name, len(segs), err, tc.want)
		}
	}
}

// A window whose prompt carries the earlier lines can come back without
// MOSS's timestamps, as one line without a speaker: it is asked again
// without them, and keeps its speakers.
func TestDiarizeTrackAsksAgainWithoutTheCarryWhenTheLabelsGo(t *testing.T) {
	d := &seqDiarizer{results: []asr.Result{
		{Segments: []asr.SpeakerSegment{{Start: 0, End: time.Second, Speaker: "S01", Text: "hello team"}}},
		{Text: "[S01] still me [S02] and me", Segments: []asr.SpeakerSegment{{Start: 0, End: 80 * time.Second, Text: "[S01] still me [S02] and me"}}},
		{Segments: []asr.SpeakerSegment{
			{Start: time.Second, End: 2 * time.Second, Speaker: "S01", Text: "still me"},
			{Start: 3 * time.Second, End: 4 * time.Second, Speaker: "S02", Text: "and me"},
		}},
	}}
	rate := asr.SampleRate
	pcm := make([]byte, rate*200*2) // 200 s: two chunks
	speech := []vad.Segment{{Start: 0, End: rate * 200}}
	segs, err := diarizeTrack(context.Background(), SourceSystem, d, asr.FileRequest{}, rate, pcm, speech, false, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(d.requests) != 3 {
		t.Fatalf("%d requests, want the second chunk asked twice", len(d.requests))
	}
	if !strings.Contains(d.requests[1].Prompt, "earlier part") || d.requests[2].Prompt != mossPrompt {
		t.Errorf("prompts %q then %q", d.requests[1].Prompt, d.requests[2].Prompt)
	}
	if !slices.Equal(d.requests[1].Audio, d.requests[2].Audio) {
		t.Error("the second ask sent other audio")
	}
	if len(segs) != 3 || segs[1].Text != "still me" || segs[2].Text != "and me" || segs[1].Speaker == "" || segs[2].Speaker == "" || segs[1].Speaker == segs[2].Speaker {
		t.Fatalf("segments %+v", segs)
	}
}

// An answer with speakers, or with nothing said, is not asked again.
func TestUnlabeled(t *testing.T) {
	for _, c := range []struct {
		res  asr.Result
		want bool
	}{
		{asr.Result{}, false},
		{asr.Result{Text: "words"}, true},
		{asr.Result{Segments: []asr.SpeakerSegment{{Text: "words"}}}, true},
		{asr.Result{Segments: []asr.SpeakerSegment{{Text: "words"}, {Speaker: "S02", Text: "more"}}}, false},
	} {
		if got := unlabeled(c.res); got != c.want {
			t.Errorf("unlabeled(%+v) = %v", c.res, got)
		}
	}
}
