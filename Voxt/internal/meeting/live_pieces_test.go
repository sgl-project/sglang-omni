package meeting

import (
	"context"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

var livePieceRule = asr.Pieces{Min: 10 * time.Second, Max: 25 * time.Second, PauseMin: 300 * time.Millisecond}

func liveFixture(t *testing.T, tuning settings.MeetingTuning) (*Manager, *overlapFileASR, *liveFakeStreamer) {
	t.Helper()
	file, streamer := &overlapFileASR{}, &liveFakeStreamer{}
	db, err := sqlitestore.Open(context.Background(), filepath.Join(t.TempDir(), "db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	m := NewManager(Config{
		Store:    db.Meetings(), // the stream's own lines are written as they come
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
	// The piece comes after the speech it covers: words over silence make no line.
	if err := tr.onPCM(ctx, speechPCM(24*time.Second, asr.SampleRate)); err != nil {
		t.Fatal(err)
	}
	streamer.streams[0].events <- piece("one", 20*time.Second)
	if err := tr.onPCM(ctx, speechPCM(time.Second, asr.SampleRate)); err != nil {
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
	ctx := context.Background()
	ts, err := findTrackSpeech(ctx, m.cfg, dir, SourceMic, l)
	if err != nil {
		t.Fatal(err)
	}
	// The 50 s the pieces recognised are not scanned again for speech.
	if len(ts.speech) == 0 || ts.speech[0].Start < rateSamples(50*time.Second) {
		t.Fatalf("the final pass scanned the pieces' audio for speech: %+v", ts.speech)
	}
	head, after := l.take(SourceMic, ts.speech)
	segs, err := finalizeTrack(ctx, m.cfg, dir, SourceMic, ts, false, head, after, nil)
	if err != nil {
		t.Fatal(err)
	}
	if n := calls(file); n != 1 || len(segs) != 3 || segs[0].Text != "one" || segs[1].Text != "two" {
		t.Errorf("the final pass asked %d times for %d lines (%+v), want once, 3 lines after the pieces'", n, len(segs), segs)
	}
}

// Microphone diarization needs the already-transcribed first piece. If the
// result identifies one speaker, the final transcript still keeps that piece.
func TestLiveMicrophonePiecesSurviveDiarization(t *testing.T) {
	for _, secondSpeaker := range []bool{true, false} {
		name := "two speakers label the live piece"
		if !secondSpeaker {
			name = "one speaker keeps the live piece"
		}
		t.Run(name, func(t *testing.T) {
			ctx := context.Background()
			manager, file, _ := liveFixture(t, settings.MeetingTuning{})
			const meetingID = "shared-microphone"
			manager.cfg.Dir = t.TempDir()
			manager.cfg.Settings = func() settings.Meeting { return settings.Meeting{Speakers: true} }
			file.texts = []string{"plain tail"}

			archive := newArchive(filepath.Join(manager.cfg.Dir, meetingID))
			micPCM := tonePCMSamples(rateSamples(2 * time.Second))
			if err := archive.Write(SourceMic, micPCM); err != nil {
				t.Fatal(err)
			}
			if err := archive.Write(SourceSystem, asr.Silence(2*time.Second)); err != nil {
				t.Fatal(err)
			}
			if err := archive.Close(); err != nil {
				t.Fatal(err)
			}
			storedMeeting, err := manager.cfg.Store.CreateMeeting(ctx, store.Meeting{
				ID: meetingID, CreatedAt: time.Now(), Status: store.MeetingFinishing,
				Mode: store.MeetingModeMeeting, Audio: meetingID, DurationMS: 2000,
			})
			if err != nil {
				t.Fatal(err)
			}
			result := asr.Result{Segments: []asr.SpeakerSegment{
				{End: time.Second, Speaker: "S01", Text: "labeled head"},
			}}
			expectedSpeakers := []string{"me", "me"}
			expectedTexts := []string{"live head", "plain tail"}
			if secondSpeaker {
				result.Segments = append(result.Segments, asr.SpeakerSegment{
					Start: time.Second, End: 2 * time.Second, Speaker: "S02", Text: "labeled tail",
				})
				expectedSpeakers = []string{"s1", "s2"}
				expectedTexts = []string{"labeled head", "labeled tail"}
			}
			diarizer := &seqDiarizer{results: []asr.Result{result}}
			manager.cfg.Diarizer = func(context.Context) (asr.Diarizer, error) { return diarizer, nil }
			manager.cfg.DiarizerReady = func() bool { return true }
			live := manager.startLivePieces(meetingID, ModeMeeting)
			if live == nil {
				t.Fatal("expected live microphone pieces")
			}
			t.Cleanup(live.discard)
			if !live.add(Segment{Source: SourceMic, End: time.Second, Speaker: "me", Text: "live head"}) {
				t.Fatal("expected the live microphone piece to be accepted")
			}
			manager.cfg.livePieces = live
			if err := FinalizePass(ctx, manager.cfg, storedMeeting, nil); err != nil {
				t.Fatal(err)
			}
			if len(diarizer.requests) != 1 || !slices.Equal(diarizer.requests[0].Audio, micPCM) {
				t.Fatalf("diarization needs one request for the whole microphone track, got %d", len(diarizer.requests))
			}
			_, segments, err := manager.cfg.Store.Meeting(ctx, meetingID)
			if err != nil {
				t.Fatal(err)
			}
			if len(segments) != len(expectedTexts) {
				t.Fatalf("got segments %+v, want %q", segments, expectedTexts)
			}
			for i, segment := range segments {
				if segment.Source != store.SegmentMic || segment.Speaker != expectedSpeakers[i] || segment.Text != expectedTexts[i] {
					t.Errorf("segment %d = %+v, want %s %q", i, segment, expectedSpeakers[i], expectedTexts[i])
				}
			}
		})
	}
}

// TestFinalPassScansFromAnEmptyPiece: a piece that came back without
// words over speech is scanned again, and recognised again from there.
func TestFinalPassScansFromAnEmptyPiece(t *testing.T) {
	m, _, _ := liveFixture(t, settings.MeetingTuning{})
	dir := t.TempDir()
	a := newArchive(dir)
	if err := a.Write(SourceMic, tonePCMSamples(rateSamples(70*time.Second))); err != nil {
		t.Fatal(err)
	}
	if err := a.Close(); err != nil {
		t.Fatal(err)
	}
	l := m.startLivePieces("m1", ModeRecording)
	s := time.Second
	l.add(Segment{Source: SourceMic, Start: 0, End: 25 * s, Text: "one"})
	l.add(Segment{Source: SourceMic, Start: 25 * s, End: 50 * s})
	ts, err := findTrackSpeech(context.Background(), m.cfg, dir, SourceMic, l)
	if err != nil {
		t.Fatal(err)
	}
	if len(ts.speech) == 0 || ts.speech[0].Start < rateSamples(25*s) || ts.speech[0].Start > rateSamples(26*s) {
		t.Fatalf("the scan does not start at the empty piece: %+v", ts.speech)
	}
	if head, after := l.take(SourceMic, ts.speech); len(head) != 1 || after != rateSamples(25*s) {
		t.Errorf("take keeps %d lines from %d, want 1 from the empty piece", len(head), after)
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
	if err := tr.onPCM(ctx, speechPCM(24*time.Second, asr.SampleRate)); err != nil { // speech: the echo, not silence, drops it
		t.Fatal(err)
	}
	streamer.streams[0].events <- piece("Kubernetes FlashAttention", 10*time.Second)
	streamer.streams[0].events <- piece("Kubernetes FlashAttention "+tr.fileReq.Prompt, 20*time.Second)
	if err := tr.onPCM(ctx, speechPCM(time.Second, asr.SampleRate)); err != nil {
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
	if l == nil || !l.has(SourceSystem) || !l.has(SourceMic) {
		t.Fatalf("pieces %+v, want both tracks while recording without MTD", l)
	}
	ready = true
	if l := m.startLivePieces("m1", ModeMeeting); l == nil || l.has(SourceSystem) {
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

// TestPieceGapIsLogged: a track whose pieces stop at a gap (the stream
// restarted) says so in the log, as its rest waits for the final pass.
func TestPieceGapIsLogged(t *testing.T) {
	var logged []string
	l := &livePieces{meeting: "m1", log: func(s string) { logged = append(logged, s) }, tracks: map[Source]*pieceTrack{SourceMic: {}}}
	l.add(Segment{Source: SourceMic, Start: 0, End: 10 * time.Second, Text: "one"})
	if l.add(Segment{Source: SourceMic, Start: 40 * time.Second, End: 50 * time.Second, Text: "two"}) {
		t.Fatal("a piece after a gap joined the lines")
	}
	if len(logged) != 1 || !strings.Contains(logged[0], "stop at 10s, a gap to 40s") {
		t.Errorf("logged %q, want the gap from 10 s to 40 s", logged)
	}
}
