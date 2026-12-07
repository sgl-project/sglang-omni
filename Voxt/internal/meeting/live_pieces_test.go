package meeting

import (
	"context"
	"fmt"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

var livePieceRule = asr.Pieces{Min: 10 * time.Second, Max: 25 * time.Second, PauseMin: 300 * time.Millisecond}

func liveFixture(t *testing.T, tuning settings.MeetingTuning) (*Manager, *overlapFileASR, *liveFakeStreamer) {
	t.Helper()
	file, streamer := &overlapFileASR{}, &liveFakeStreamer{}
	m := NewManager(Config{
		Settings: func() settings.Meeting { return settings.Meeting{} },
		Tuning:   func() settings.MeetingTuning { return tuning },
		ASR: func(context.Context, Source) (TrackASR, error) {
			return TrackASR{Caps: asr.Caps{File: true, Stream: true}, Streamer: streamer, File: file, Pieces: livePieceRule}, nil
		},
	})
	return m, file, streamer
}

func calls(f *overlapFileASR) int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.n
}

// TestTrackPiecesReachTheMeeting: a piece of a track's stream reaches the
// meeting's pieces on the meeting's timeline, as the microphone's line.
func TestTrackPiecesReachTheMeeting(t *testing.T) {
	m, _, streamer := liveFixture(t, settings.MeetingTuning{})
	m.timeline = newTimeline(time.Now, time.Now())
	m.timeline.Begin(SourceMic, "job", 5*time.Second) // after a pause, say
	l := m.startLivePieces("m1", ModeRecording)
	m.cfg.livePieces = l
	ctx := context.Background()
	tr, err := m.newTrackTranscriber(ctx, SourceMic, "job")
	if err != nil {
		t.Fatal(err)
	}
	l.tracks[SourceMic].done = samplesAt(5 * time.Second)
	streamer.streams[0].events <- piece("one", 20*time.Second)
	if err := tr.onPCM(ctx, silencePCM(25*time.Second, asr.SampleRate)); err != nil {
		t.Fatal(err)
	}
	head, after := l.take(SourceMic, nil)
	if len(head) != 1 || head[0].Text != "one" || head[0].Start != 5*time.Second || head[0].End != 25*time.Second || head[0].Speaker != "me" {
		t.Fatalf("pieces %+v, want one line from 5 s to 25 s, mine", head)
	}
	if after != samplesAt(25*time.Second) {
		t.Errorf("the final pass starts at %d, want 25 s", after)
	}
}

// TestPiecesPlacedInTheArchive: a piece lands where the archive put its
// audio, past the silence the archive padded a capture gap with.
func TestPiecesPlacedInTheArchive(t *testing.T) {
	tr := &trackTranscriber{}
	feed := func(d time.Duration, end time.Duration) {
		n := int(d * asr.BytesPerSecond / time.Second)
		tr.noteArchive(n, int64(samplesAt(end)))
		tr.pcmBytes += int64(n)
	}
	s := time.Second
	feed(10*s, 10*s)
	feed(10*s, 23*s) // 3 s padded before it
	for _, c := range []struct{ stream, want time.Duration }{{0, 0}, {5 * s, 5 * s}, {15 * s, 18 * s}, {20 * s, 23 * s}} {
		if got, ok := tr.archiveAt(c.stream); !ok || got != c.want {
			t.Errorf("the stream's %v is the archive's %v, want %v", c.stream, got, c.want)
		}
	}
}

// TestLivePiecesLeaveTheRestToTheFinalPass: 70 s recorded without a pause,
// of which the stream recognised the first 50 s in two pieces while the
// meeting recorded: the final pass asks only for the 20 s after them, not
// three pieces from the start (TestFinalizeCutsAsDictation).
func TestLivePiecesLeaveTheRestToTheFinalPass(t *testing.T) {
	m, file, _ := liveFixture(t, settings.MeetingTuning{})
	dir := t.TempDir()
	a := newArchive(dir)
	if err := a.Write(SourceMic, tonePCMSamples(rateSamples(70*time.Second))); err != nil {
		t.Fatal(err)
	}
	if err := a.Close(); err != nil {
		t.Fatal(err)
	}
	l := m.startLivePieces("m1", ModeRecording)
	if l == nil {
		t.Fatal("no pieces while recording")
	}
	s := time.Second
	l.add(Segment{Source: SourceMic, Start: 0, End: 25 * s, Text: "one"})
	l.add(Segment{Source: SourceMic, Start: 25 * s, End: 50 * s, Text: "two"})
	head, after := l.take(SourceMic, nil)
	ctx := context.Background()
	ts, err := findTrackSpeech(ctx, m.cfg, dir, SourceMic)
	if err != nil {
		t.Fatal(err)
	}
	segs, err := finalizeTrack(ctx, m.cfg, dir, SourceMic, ts, false, head, after, nil)
	if err != nil {
		t.Fatal(err)
	}
	if n := calls(file); n != 1 || len(segs) != 3 || segs[0].Text != "one" || segs[1].Text != "two" {
		t.Errorf("the final pass asked %d times for %d lines (%+v), want once, 3 lines after the pieces'", n, len(segs), segs)
	}
}

// TestLivePiecesStopAtAGap: a piece that starts well past the last one's
// end (the stream before it looped) stops the track's lines there; the
// final pass recognises the rest.
func TestLivePiecesStopAtAGap(t *testing.T) {
	m, _, _ := liveFixture(t, settings.MeetingTuning{})
	l := m.startLivePieces("m1", ModeRecording)
	s := time.Second
	l.add(Segment{Source: SourceMic, Start: 0, End: 25 * s, Text: "one"})
	l.add(Segment{Source: SourceMic, Start: 25*s + 500*time.Millisecond, End: 40 * s, Text: "two"}) // a pause's restart
	l.add(Segment{Source: SourceMic, Start: 50 * s, End: 70 * s, Text: "three"})
	l.add(Segment{Source: SourceMic, Start: 70 * s, End: 90 * s, Text: "four"})
	head, after := l.take(SourceMic, nil)
	if len(head) != 2 || head[1].Text != "two" || after != samplesAt(40*s) {
		t.Fatalf("%d lines up to sample %d, want 2 up to 40 s", len(head), after)
	}
}

// TestLivePiecesOff: with Work only after stop on, without the
// Experimental rows, or with a model that does not stream pieces, nothing
// is taken from the recording.
func TestLivePiecesOff(t *testing.T) {
	m, _, _ := liveFixture(t, settings.MeetingTuning{AfterStop: true})
	if l := m.startLivePieces("m1", ModeRecording); l != nil {
		t.Error("pieces while recording with Work only after stop on")
	}
	m.cfg.Tuning = nil
	if l := m.startLivePieces("m1", ModeRecording); l != nil {
		t.Error("pieces while recording without the tuning rows")
	}
	m.cfg.Tuning = func() settings.MeetingTuning { return settings.MeetingTuning{} }
	m.cfg.ASR = func(context.Context, Source) (TrackASR, error) {
		return TrackASR{Caps: asr.Caps{File: true}, File: &overlapFileASR{}, Pieces: livePieceRule}, nil
	}
	if l := m.startLivePieces("m1", ModeRecording); l != nil {
		t.Error("pieces while recording from a model that only recognises files")
	}
}

// TestCorrectionLandedLooksAtTheSummary: once a batch corrected while
// recording lands, the summary looks at the lines that settled, without
// waiting for another piece (the meeting may have gone quiet).
func TestCorrectionLandedLooksAtTheSummary(t *testing.T) {
	m, _, _ := correctFixture(t)
	m.cfg.Tuning = func() settings.MeetingTuning { return settings.MeetingTuning{} }
	m.cfg.Clean = func() settings.CleanTuning { return settings.CleanTuning{PartWords: 4} }
	o := m.startCorrectOverlap("m")
	looked := make(chan bool, 1)
	o.landed = func() {
		o.mu.Lock()
		defer o.mu.Unlock()
		looked <- o.fixed["Box one"] != ""
	}
	m.cfg.correctOverlap = o
	m.feedCorrection("m", []Segment{{Text: "Box one"}, {Text: "Box two"}, {Text: "Box three"}})
	select {
	case fixed := <-looked:
		if !fixed {
			t.Error("the summary looked before the batch's lines were corrected")
		}
	case <-time.After(5 * time.Second):
		t.Fatal("the summary never looked after the correction landed")
	}
}

// TestFeedCorrection: the lines of a piece recognised while recording
// are corrected as the piece comes, another meeting's are not, and the
// final pass's speculation skips the lines asked.
func TestFeedCorrection(t *testing.T) {
	m, _, chat := correctFixture(t)
	m.cfg.Tuning = func() settings.MeetingTuning { return settings.MeetingTuning{} }
	m.cfg.Clean = func() settings.CleanTuning { return settings.CleanTuning{PartWords: 4} }
	o := m.startCorrectOverlap("m")
	m.cfg.correctOverlap = o
	m.feedCorrection("m", []Segment{{Text: "Box one"}, {Text: "Box two"}, {Text: "Box three"}})
	m.feedCorrection("other", []Segment{{Text: "Box four"}, {Text: "Box five"}, {Text: "Box six"}})
	fixed := o.take()
	if len(fixed) != 3 || fixed["Box one"] != "Voxt one" || fixed["Box three"] != "Voxt three" {
		t.Fatalf("corrected while recording: %v, want the piece's three lines", fixed)
	}
	o.speculate(m.cfg, []Segment{{Text: "Box one"}, {Text: "Box two"}, {Text: "Box three"}, {Text: "Box four"}})
	o.take()
	if n := len(chat.reqs); n != 3 {
		t.Fatalf("%d requests, want 3: the lines asked while recording are not asked again", n)
	}
	if got := o.take()["Box four"]; got != "Voxt four" {
		t.Errorf("the line after the piece: %q", got)
	}
}

// TestPieceWithSpeechButNoWordsAgain: a piece that came back with no words
// where the track has speech is recognised again by the final pass, from
// there on; one over silence is not.
func TestPieceWithSpeechButNoWordsAgain(t *testing.T) {
	l := &livePieces{tracks: map[Source]*pieceTrack{SourceMic: {}}}
	sec := func(n int) time.Duration { return time.Duration(n) * time.Second }
	for _, s := range []Segment{{Source: SourceMic, End: sec(10), Text: "one"}, {Source: SourceMic, Start: sec(10), End: sec(20)}, {Source: SourceMic, Start: sec(20), End: sec(30), Text: "three"}} {
		l.add(s)
	}
	if head, from := l.take(SourceMic, []vad.Segment{{Start: samplesAt(sec(2)), End: samplesAt(sec(8))}}); len(head) != 2 || from != samplesAt(sec(30)) {
		t.Errorf("silence in the empty piece: %d lines, from %d; want 2, from 30 s", len(head), from)
	}
	if head, from := l.take(SourceMic, []vad.Segment{{Start: samplesAt(sec(12)), End: samplesAt(sec(15))}}); len(head) != 1 || from != samplesAt(sec(10)) {
		t.Errorf("speech in the empty piece: %d lines, from %d; want 1, from 10 s", len(head), from)
	}
}

// TestPieceEchoDropped: a piece that only repeats the dictionary or the
// prompt, as a model may over silence, is no words, as the final pass's
// lines are.
func TestPieceEchoDropped(t *testing.T) {
	m, _, streamer := liveFixture(t, settings.MeetingTuning{})
	m.timeline = newTimeline(time.Now, time.Now())
	m.timeline.Begin(SourceMic, "job", 0)
	l := m.startLivePieces("m1", ModeRecording)
	m.cfg.livePieces = l
	ctx := context.Background()
	tr, err := m.newTrackTranscriber(ctx, SourceMic, "job")
	if err != nil {
		t.Fatal(err)
	}
	tr.fileReq.Hints = []string{"Kubernetes", "FlashAttention"}
	tr.fileReq.Prompt = "This meeting is about the release of the new speech model and its training data."
	streamer.streams[0].events <- piece("Kubernetes FlashAttention", 10*time.Second)
	streamer.streams[0].events <- piece("Kubernetes FlashAttention "+tr.fileReq.Prompt, 20*time.Second)
	if err := tr.onPCM(ctx, silencePCM(25*time.Second, asr.SampleRate)); err != nil {
		t.Fatal(err)
	}
	if head, _ := l.take(SourceMic, nil); len(head) != 0 {
		t.Errorf("lines %+v, want the echo dropped", head)
	}
}

// TestSystemTrackLiveWithoutMTD: a meeting whose MTD is not ready (not
// installed, or a language it does not know) recognises the system track
// while it records, like the microphone's; with MTD ready the system track
// waits for it at the end.
func TestSystemTrackLiveWithoutMTD(t *testing.T) {
	m, _, _ := liveFixture(t, settings.MeetingTuning{})
	ready := false
	m.cfg.Diarizer = func(context.Context) (asr.Diarizer, error) {
		t.Error("MTD loaded when the recording started")
		return nil, nil
	}
	m.cfg.DiarizerReady = func() bool { return ready }
	l := m.startLivePieces("m1", ModeMeeting)
	if l == nil || !l.has(SourceSystem) || !l.all {
		t.Fatalf("pieces %+v, want both tracks while recording without MTD", l)
	}
	ready = true
	if l := m.startLivePieces("m1", ModeMeeting); l == nil || l.has(SourceSystem) || l.all {
		t.Errorf("pieces %+v, want the system track left to MTD", l)
	}
}

// TestPiecePunctuationOnlyDropped: a piece over silence that comes back as
// only punctuation ("。") is no words, not a line of its own.
func TestPiecePunctuationOnlyDropped(t *testing.T) {
	for _, text := range []string{"。", " ... ", "？！"} {
		if got := sanitizeSegmentText(text, asr.FileRequest{}, true); got != "" {
			t.Errorf("%q kept as %q", text, got)
		}
	}
	if got := sanitizeSegmentText("好。", asr.FileRequest{}, true); got != "好。" {
		t.Errorf("a word with its full stop: %q", got)
	}
}

// TestQuietTrackKeepsTheWindowsMoving: while the other side says nothing,
// its stream still cuts pieces, empty ones, so its track moves on and the
// microphone's lines settle for the summary instead of waiting for the end.
func TestQuietTrackKeepsTheWindowsMoving(t *testing.T) {
	l := &livePieces{meeting: "m", all: true, tracks: map[Source]*pieceTrack{SourceMic: {}, SourceSystem: {}}}
	o := &correctionOverlap{meeting: "m", fixed: map[string]string{}}
	sec := func(n int) time.Duration { return time.Duration(n) * time.Second }
	for i := 0; i < 12; i++ { // two minutes of both tracks: the mic talks, the system track is silent
		text := fmt.Sprintf("mic line %d", i)
		l.add(Segment{Source: SourceMic, Start: sec(10 * i), End: sec(10 * (i + 1)), Text: text})
		o.fixed[text] = text
		l.add(Segment{Source: SourceSystem, Start: sec(10 * i), End: sec(10 * (i + 1))})
	}
	if got := len(l.settled(o)); got < 11 {
		t.Errorf("%d mic lines settled while the other side was quiet, want all but the last", got)
	}
}
