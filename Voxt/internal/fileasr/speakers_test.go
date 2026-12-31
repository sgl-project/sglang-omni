package fileasr

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/historyapi"
)

// fakeDiarizer answers request n with results[n], or with answer, and
// keeps the requests.
type fakeDiarizer struct {
	mu       sync.Mutex
	results  []asr.Result
	answer   func(context.Context, asr.FileRequest) (asr.Result, error)
	requests []asr.FileRequest
}

func (f *fakeDiarizer) Caps() asr.Caps { return asr.Caps{File: true} }

func (f *fakeDiarizer) Diarize(ctx context.Context, req asr.FileRequest) (asr.Result, error) {
	f.mu.Lock()
	f.requests = append(f.requests, req)
	n := len(f.requests)
	f.mu.Unlock()
	if f.answer != nil {
		return f.answer(ctx, req)
	}
	return f.results[n-1], nil
}

func speakerServer(t *testing.T, d asr.Diarizer) string {
	return serve(t, &Server{
		Open: func(context.Context, string) (Recognize, error) { return numbered(), nil },
		OpenSpeakers: func(_ context.Context, lang string) (asr.Diarizer, asr.FileRequest, error) {
			return d, asr.FileRequest{Format: "pcm", SampleRate: asr.SampleRate, Lang: lang}, nil
		},
	})
}

// A recording longer than one two-minute part: each segment names its
// speaker, and the second part's voice, which the model numbered from 1
// again, keeps the number the first part gave it (the line both parts
// heard anchors it, and the second request carries the labeled lines).
func TestSpeakersKeepTheirNumbersAcrossParts(t *testing.T) {
	d := &fakeDiarizer{results: []asr.Result{
		{Segments: []asr.SpeakerSegment{
			{Start: 0, End: time.Second, Speaker: "S01", Text: "hello team"},
			{Start: 119 * time.Second, End: 120 * time.Second, Speaker: "S02", Text: "good point let us ship it"},
		}},
		{Segments: []asr.SpeakerSegment{
			{Start: 100 * time.Millisecond, End: 1100 * time.Millisecond, Speaker: "S01", Text: "good point let us ship it"},
			{Start: 2 * time.Second, End: 3 * time.Second, Speaker: "S01", Text: "next steps now"},
		}},
	}}
	path := speakerServer(t, d)
	var got []Segment
	var progress []float64
	err := TranscribeSpeakers(path, "en", speech(1, 200*time.Second, 0), func(s Segment) error {
		got = append(got, s)
		return nil
	}, func(done float64) { progress = append(progress, done) })
	if err != nil {
		t.Fatal(err)
	}
	if len(d.requests) != 2 || d.requests[0].Lang != "en" || len(d.requests[0].Audio) > 121*asr.SampleRate*2 {
		t.Fatalf("%d requests, want two parts of at most two minutes", len(d.requests))
	}
	if !strings.Contains(d.requests[1].Prompt, "[S02] good point let us ship it") {
		t.Errorf("the second part's prompt carries no labeled lines: %q", d.requests[1].Prompt)
	}
	var b strings.Builder
	Write(&b, got, FormatText)
	if b.String() != "Speaker 1: hello team\nSpeaker 2: good point let us ship it\nSpeaker 2: next steps now\n" {
		t.Errorf("text %q", b.String())
	}
	if len(got) == 3 && (got[2].Start < 119*time.Second || got[2].Start > 123*time.Second) {
		t.Errorf("the second part's segment starts at %v", got[2].Start)
	}
	// By audio: the first part's share of the speech, then done.
	if len(progress) != 3 || progress[0] != 0 || progress[1] <= 0 || progress[1] >= 1 || progress[2] != 1 {
		t.Errorf("progress %v", progress)
	}
}

// A part whose answer ran past the model's token limit is asked again in
// halves, as in a meeting.
func TestSpeakersHalveAPartPastTheTokenLimit(t *testing.T) {
	d, asks := &fakeDiarizer{}, 0
	d.answer = func(_ context.Context, req asr.FileRequest) (asr.Result, error) {
		asks++
		res := asr.Result{Segments: []asr.SpeakerSegment{{Start: 0, End: time.Second, Speaker: "S01", Text: fmt.Sprintf("line %d", asks)}}}
		if asr.Duration(req.Audio, asr.SampleRate) > 40*time.Second {
			return res, &asr.Error{Kind: asr.KindServer, Code: asr.CodeTokenLimit, Detail: "speaker diarization reached the token limit"}
		}
		return res, nil
	}
	var got []Segment
	err := TranscribeSpeakers(speakerServer(t, d), "", speech(1, 120*time.Second, 0), func(s Segment) error {
		got = append(got, s)
		return nil
	}, nil)
	if err != nil || len(got) != 4 || got[3].Speaker != "Speaker 1" || got[3].Start < 89*time.Second {
		t.Fatalf("segments %+v, err %v: want one from each quarter (%d requests)", got, err, len(d.requests))
	}
}

// Without speakers the answer is the one from before them: no speaker on
// the wire or in the output. A recording without speech asks the model
// nothing.
func TestSpeakersOnlyWhenAsked(t *testing.T) {
	d := &fakeDiarizer{}
	path := speakerServer(t, d)
	var got []Segment
	if err := Transcribe(path, "", speech(1, time.Second, time.Second), func(s Segment) error {
		got = append(got, s)
		return nil
	}); err != nil || len(got) != 1 || len(d.requests) != 0 {
		t.Fatalf("segments %+v, err %v, %d diarizer requests", got, err, len(d.requests))
	}
	line, _ := json.Marshal(reply{Segment: &got[0]})
	if strings.Contains(string(line), "speaker") || got[0].Text != "line 1" {
		t.Errorf("reply line %s", line)
	}
	if err := TranscribeSpeakers(path, "", make([]byte, 64000), func(s Segment) error {
		t.Fatalf("silence gave %+v", s)
		return nil
	}, nil); err != nil || len(d.requests) != 0 {
		t.Fatalf("silence: err %v, %d requests", err, len(d.requests))
	}
}

func TestWriteStartsACueWithItsSpeaker(t *testing.T) {
	segs := []Segment{
		{Start: 0, End: time.Second, Text: "Hello", Speaker: "Speaker 1"},
		{Start: time.Second, End: 2 * time.Second, Text: " no label "},
		{Start: 2 * time.Second, End: 3 * time.Second, Text: "你好", Speaker: "Speaker 2"},
	}
	var b strings.Builder
	Write(&b, segs, FormatSRT)
	want := "1\n00:00:00,000 --> 00:00:01,000\nSpeaker 1: Hello\n\n2\n00:00:01,000 --> 00:00:02,000\nno label\n\n3\n00:00:02,000 --> 00:00:03,000\nSpeaker 2: 你好\n"
	if b.String() != want {
		t.Errorf("srt %q", b.String())
	}
	b.Reset()
	Write(&b, segs, FormatText)
	if b.String() != "Speaker 1: Hello\nno label\nSpeaker 2: 你好\n" {
		t.Errorf("text %q", b.String())
	}
}

// The model that cannot tell speakers apart fails the request before any
// audio is recognised, and an app from before --speakers (no
// OpenSpeakers: it refuses the op) is named as such instead of answering
// without speakers.
func TestSpeakersFailWithoutTheModelOrOnAnOlderApp(t *testing.T) {
	opened := 0
	open := func(context.Context, string) (Recognize, error) { opened++; return numbered(), nil }
	path := serve(t, &Server{Open: open, OpenSpeakers: func(context.Context, string) (asr.Diarizer, asr.FileRequest, error) {
		return nil, asr.FileRequest{}, errors.New("--speakers needs MOSS-Transcribe-Diarize")
	}})
	each := func(s Segment) error { t.Fatalf("segment %+v", s); return nil }
	if err := TranscribeSpeakers(path, "", speech(1, time.Second, 0), each, nil); err == nil || err.Error() != "--speakers needs MOSS-Transcribe-Diarize" {
		t.Fatalf("wrong model: %v", err)
	}
	old := serve(t, &Server{Open: open})
	if err := TranscribeSpeakers(old, "", speech(1, time.Second, 0), each, nil); err == nil || !strings.Contains(err.Error(), "older than --speakers") {
		t.Fatalf("older app: %v", err)
	}
	if opened != 0 {
		t.Fatalf("the plain model was opened %d times", opened)
	}
}

// The command going away (Ctrl-C) stops the model's work.
func TestSpeakersStopWhenTheCommandLeaves(t *testing.T) {
	asked, stopped := make(chan struct{}), make(chan struct{})
	d := &fakeDiarizer{answer: func(ctx context.Context, _ asr.FileRequest) (asr.Result, error) {
		close(asked)
		<-ctx.Done()
		close(stopped)
		return asr.Result{}, ctx.Err()
	}}
	conn, err := historyapi.Dial(speakerServer(t, d))
	if err != nil {
		t.Fatal(err)
	}
	pcm := speech(1, time.Second, 0)
	head, _ := json.Marshal(Request{Op: OpSpeakers, Bytes: int64(len(pcm))})
	conn.Write(append(append(head, '\n'), pcm...))
	<-asked
	conn.Close()
	select {
	case <-stopped:
	case <-time.After(10 * time.Second):
		t.Fatal("the model kept working after the command left")
	}
}
