package meeting

import (
	"context"
	"maps"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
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

func TestReprocessKeepsConfirmedSpeakerOnPauseCommit(t *testing.T) {
	ctx, cfg, repo, mt, _ := overlapFixture(t, 2, 2, []string{"local"}, []string{"new words"})
	var c Committer
	c.Partial("old words")
	line, ok := c.Tick(2*time.Second, time.Second)
	if !ok || line.Final {
		t.Fatal("expected a pause commit before ASR final")
	}
	line.Source, line.Speaker = SourceSystem, "s1"
	if err := repo.AppendSegments(ctx, mt.Seq, []store.MeetingSegment{line.Row()}); err != nil {
		t.Fatal(err)
	}
	m := NewManager(cfg)
	if err := m.RenameSpeakers(ctx, mt.ID, map[string]string{"s1": "Pat"}); err != nil {
		t.Fatal(err)
	}
	if err := m.Reprocess(ctx, mt.ID); err != nil {
		t.Fatal(err)
	}
	saved, rows, err := repo.Meeting(ctx, mt.ID)
	if err != nil {
		t.Fatal(err)
	}
	remote := labeledSystemTrack(rows)
	if len(remote) != 1 || remote[0].Text != "new words" || remote[0].Speaker != "s1" || speakerNames(saved.Speakers)["s1"] != "Pat" {
		t.Fatalf("retranscribed rows: %+v, names: %s", rows, saved.Speakers)
	}
}

func TestPlainRetranscriptionRejectsUncertainPauseRows(t *testing.T) {
	for _, row := range []store.MeetingSegment{
		{Speaker: "s1", Text: " \t"},
		{Speaker: "~1", Text: "preview"},
		{Speaker: "s01", Text: "invalid ID"},
		{Speaker: "s1", Text: "partial coverage", StartMS: 1},
	} {
		row.Source, row.EndMS = store.SegmentSystem, 2000
		got := []Segment{{End: 2 * time.Second, Text: "new words"}}
		keepLiveSpeakers(got, SourceSystem, []store.MeetingSegment{row}, map[string]string{"s1": "Pat"})
		if got[0].Speaker != "" {
			t.Errorf("inherited %q from %+v", got[0].Speaker, row)
		}
	}
}

func TestReprocessJoinsAdjacentCaptionsByOneSpeaker(t *testing.T) {
	ctx, cfg, repo, mt, _ := overlapFixture(t, 2, 2, []string{"local"}, []string{"new words"})
	old := []store.MeetingSegment{
		{Source: store.SegmentSystem, EndMS: 1000, Speaker: "s7", Text: "one"},
		{Source: store.SegmentSystem, Idx: 1, StartMS: 1000, EndMS: 2000, Speaker: "s7", Text: "two", Final: true},
	}
	if err := repo.AppendSegments(ctx, mt.Seq, old); err != nil {
		t.Fatal(err)
	}
	m := NewManager(cfg)
	if err := m.RenameSpeakers(ctx, mt.ID, map[string]string{"s7": "Pat"}); err != nil {
		t.Fatal(err)
	}
	if err := m.Reprocess(ctx, mt.ID); err != nil {
		t.Fatal(err)
	}
	saved, rows, err := repo.Meeting(ctx, mt.ID)
	if err != nil {
		t.Fatal(err)
	}
	remote := labeledSystemTrack(rows)
	if len(remote) != 1 || remote[0].Text != "new words" || remote[0].Speaker != "s7" || speakerNames(saved.Speakers)["s7"] != "Pat" {
		t.Fatalf("retranscribed rows: %+v, names: %s", rows, saved.Speakers)
	}
}

func TestPlainRetranscriptionRejectsUncertainJoins(t *testing.T) {
	for _, next := range []store.MeetingSegment{
		{StartMS: 999, Speaker: "s7", Text: "overlap"},
		{StartMS: 1001, Speaker: "s7", Text: "gap"},
		{StartMS: 1000, Speaker: "s2", Text: "reply"},
		{StartMS: 1000, Speaker: "s7", Text: " "},
	} {
		next.Source, next.EndMS = store.SegmentSystem, 2000
		old := []store.MeetingSegment{{Source: store.SegmentSystem, EndMS: 1000, Speaker: "s7", Text: "old"}, next}
		got := []Segment{{End: 2 * time.Second, Text: "new"}}
		keepLiveSpeakers(got, SourceSystem, old, nil)
		if got[0].Speaker != "" {
			t.Errorf("joined across %+v: %q", next, got[0].Speaker)
		}
	}
}

func TestReprocessSpeakerBoundary(t *testing.T) {
	old := []store.MeetingSegment{
		{Source: store.SegmentSystem, Speaker: "s7", EndMS: 60000, Final: true},
		{Source: store.SegmentSystem, Speaker: "s2", StartMS: 60000, EndMS: 120000, Final: true},
	}
	for _, shift := range []time.Duration{-10 * time.Millisecond, 0, time.Millisecond, 10 * time.Millisecond} {
		cut := time.Minute + shift
		first := Segment{Speaker: "s2", End: cut, Text: "one", Translation: "一", Final: true}
		second := Segment{Speaker: "s7", Start: cut, End: 2 * time.Minute, Text: "two", Translation: "二", Final: true}
		got := []Segment{first, second}
		keepLiveSpeakers(got, SourceSystem, old, nil)
		first.Speaker, second.Speaker = "s7", "s2"
		if got[0] != first || got[1] != second {
			t.Errorf("shift %v: %+v", shift, got)
		}
	}
}

func TestReprocessRejectsMixedSpeakers(t *testing.T) {
	for _, tc := range []struct {
		name                               string
		oldEnd, oldStart, newEnd, newStart int64
	}{
		{"over one frame", 2000, 2000, 2011, 2011},
		{"old overlap", 2005, 2000, 2010, 2010},
		{"new overlap", 2000, 2000, 2010, 2000},
		{"merged reply", 2000, 2000, 2400, 2400},
		{"gap", 2000, 2005, 2010, 2010},
	} {
		t.Run(tc.name, func(t *testing.T) {
			old := []store.MeetingSegment{
				{Source: store.SegmentSystem, Speaker: "s1", EndMS: tc.oldEnd},
				{Source: store.SegmentSystem, Speaker: "s2", StartMS: tc.oldStart, EndMS: 4000},
			}
			got := []Segment{
				{Speaker: "s1", End: time.Duration(tc.newEnd) * time.Millisecond},
				{Speaker: "s2", Start: time.Duration(tc.newStart) * time.Millisecond, End: 4 * time.Second},
			}
			names := map[string]string{"s1": "Ann", "s2": "Bob", "s3": "Reserved"}
			keepLiveSpeakers(got, SourceSystem, old, names)
			if got[0].Speaker != "s4" || got[1].Speaker != "s2" {
				t.Fatalf("unexpected matches: %+v", got)
			}
		})
	}
}

func TestShiftedBoundaryCannotHideShortReplyOrCompetingClaim(t *testing.T) {
	old := []store.MeetingSegment{
		{Source: store.SegmentSystem, Speaker: "s1", EndMS: 2000},
		{Source: store.SegmentSystem, Speaker: "s2", StartMS: 2000, EndMS: 4000},
	}
	cut := 2010 * time.Millisecond
	names := map[string]string{"s1": "Ann", "s2": "Bob"}
	short := []Segment{
		{Speaker: "s1", End: cut},
		{Speaker: "s2", Start: cut, End: cut + 200*time.Millisecond},
	}
	keepLiveSpeakers(short, SourceSystem, old, names)
	if names[short[0].Speaker] != "" || names[short[1].Speaker] != "" {
		t.Fatalf("short reply: %+v", short)
	}
	split := []Segment{
		{Speaker: "s1", End: time.Second},
		{Speaker: "s3", Start: time.Second, End: cut},
		{Speaker: "s2", Start: cut, End: 4 * time.Second},
	}
	keepLiveSpeakers(split, SourceSystem, old, names)
	if names[split[0].Speaker] != "" || names[split[1].Speaker] != "" || split[2].Speaker != "s2" {
		t.Fatalf("two voices claimed Ann: %+v", split)
	}
}

func TestReprocessKeepsNamesWhenMOSSRestartsNumbering(t *testing.T) {
	ctx, cfg, repo, mt, _ := overlapFixture(t, 2, 130, []string{"local", "local"}, nil)
	cfg.Privacy = func() settings.Privacy { return settings.Privacy{KeepHistory: true, KeepAudio: true} }
	cfg.Settings = func() settings.Meeting { return settings.Meeting{Speakers: true} }
	first := asr.Result{Segments: []asr.SpeakerSegment{
		{Speaker: "S01", End: 2 * time.Second, Text: "first turn"},
		{Speaker: "S02", Start: 3 * time.Second, End: 5 * time.Second, Text: "second turn"},
	}}
	second := asr.Result{Segments: []asr.SpeakerSegment{
		{Speaker: "S01", Start: 3 * time.Second, End: 5 * time.Second, Text: "another question"},
		{Speaker: "S02", Start: 6 * time.Second, End: 8 * time.Second, Text: "last reply"},
	}}
	d := &seqDiarizer{results: []asr.Result{first, second, first, second}}
	cfg.Diarizer = func(context.Context) (asr.Diarizer, error) { return d, nil }
	want := []string{"s7", "s8", "s8", "s7"}
	var original []store.MeetingSegment
	for i, start := range []int64{0, 3000, 121880, 124880} {
		original = append(original, store.MeetingSegment{
			MeetingSeq: mt.Seq, Idx: i, Source: store.SegmentSystem, Speaker: want[i],
			StartMS: start, EndMS: start + 2000, Text: "old", Final: true,
		})
	}
	if err := repo.AppendSegments(ctx, mt.Seq, original); err != nil {
		t.Fatal(err)
	}
	m := NewManager(cfg)
	names := map[string]string{"s7": "Ann", "s8": "Bob"}
	if err := m.RenameSpeakers(ctx, mt.ID, names); err != nil {
		t.Fatal(err)
	}
	for range 2 {
		if err := m.Reprocess(ctx, mt.ID); err != nil {
			t.Fatal(err)
		}
		saved, rows, err := repo.Meeting(ctx, mt.ID)
		remote := labeledSystemTrack(rows)
		if err != nil || len(remote) != len(want) || !maps.Equal(speakerNames(saved.Speakers), names) {
			t.Fatalf("rows=%+v names=%s err=%v", rows, saved.Speakers, err)
		}
		for i, line := range remote {
			if line.Speaker != want[i] || line.Text != d.results[i/2].Segments[i%2].Text ||
				line.Start.Milliseconds() != original[i].StartMS || line.End.Milliseconds() != original[i].EndMS {
				t.Errorf("turn %d: got %+v, want speaker %s at %d ms", i, line, want[i], original[i].StartMS)
			}
		}
	}
}

func TestReprocessSavesShiftedSpeakerNames(t *testing.T) {
	ctx, cfg, repo, mt, _ := overlapFixture(t, 2, 4, []string{"local", "local"}, nil)
	cfg.Privacy = func() settings.Privacy { return settings.Privacy{KeepHistory: true, KeepAudio: true} }
	cfg.Settings = func() settings.Meeting { return settings.Meeting{Speakers: true} }
	result := asr.Result{Segments: []asr.SpeakerSegment{
		{Speaker: "S01", End: 2010 * time.Millisecond, Text: "new first"},
		{Speaker: "S02", Start: 2010 * time.Millisecond, End: 4 * time.Second, Text: "new second"},
	}}
	d := &seqDiarizer{results: []asr.Result{result, result}}
	cfg.Diarizer = func(context.Context) (asr.Diarizer, error) { return d, nil }
	original := []store.MeetingSegment{
		{MeetingSeq: mt.Seq, Source: store.SegmentSystem, Speaker: "s7", EndMS: 2000, Text: "first", Translation: "一", Final: true},
		{MeetingSeq: mt.Seq, Idx: 1, Source: store.SegmentSystem, Speaker: "s8", StartMS: 2000, EndMS: 4000, Text: "second", Translation: "二", Final: true},
	}
	if err := repo.AppendSegments(ctx, mt.Seq, original); err != nil {
		t.Fatal(err)
	}
	m := NewManager(cfg)
	names := map[string]string{"s7": "Ann", "s8": "Bob"}
	if err := m.RenameSpeakers(ctx, mt.ID, names); err != nil {
		t.Fatal(err)
	}
	// Automatic finalization keeps the existing transcript and translations.
	cfg.preserveLiveSpeakers = true
	if err := FinalizePass(ctx, cfg, mt, nil); err != nil {
		t.Fatal(err)
	}
	_, kept, err := repo.Meeting(ctx, mt.ID)
	if err != nil || len(kept) < 2 || kept[0] != original[0] || kept[1] != original[1] {
		t.Fatalf("automatic finalization: %+v err=%v", kept, err)
	}
	// Explicit retranscription replaces the words, not the manual names.
	if err := m.Reprocess(ctx, mt.ID); err != nil {
		t.Fatal(err)
	}
	saved, rows, err := repo.Meeting(ctx, mt.ID)
	if err != nil || !maps.Equal(speakerNames(saved.Speakers), names) {
		t.Fatalf("names=%s err=%v", saved.Speakers, err)
	}
	remote := labeledSystemTrack(rows)
	if len(remote) != 2 || remote[0].Speaker != "s7" || remote[1].Speaker != "s8" ||
		remote[0].Text != "new first" || remote[1].Text != "new second" ||
		remote[0].Translation != "" || remote[1].Translation != "" {
		t.Fatalf("retranscribed rows: %+v", rows)
	}
}

// TestContinueProcessingKeepsLiveSpeakers: Continue processing on a meeting
// whose final pass failed lost the speakers labelled while it recorded (a
// Windows meeting with live labels came back as one "Others" block), where
// the first pass keeps them.
func TestContinueProcessingKeepsLiveSpeakers(t *testing.T) {
	ctx, cfg, repo, mt, _ := overlapFixture(t, 2, 4, []string{"local"}, []string{"new first", "new second"})
	cfg.Settings = func() settings.Meeting { return settings.Meeting{LiveSpeakers: true} }
	live := []store.MeetingSegment{
		{MeetingSeq: mt.Seq, Source: store.SegmentSystem, Speaker: "s1", EndMS: 2000, Text: "first", Final: true},
		{MeetingSeq: mt.Seq, Idx: 1, Source: store.SegmentSystem, Speaker: "s2", StartMS: 2000, EndMS: 4000, Text: "second", Final: true},
	}
	if err := repo.AppendSegments(ctx, mt.Seq, live); err != nil {
		t.Fatal(err)
	}
	mt.Status = store.MeetingInterrupted
	if err := repo.UpdateMeeting(ctx, mt); err != nil {
		t.Fatal(err)
	}
	if err := NewManager(cfg).Reprocess(ctx, mt.ID); err != nil {
		t.Fatal(err)
	}
	_, rows, err := repo.Meeting(ctx, mt.ID)
	if remote := labeledSystemTrack(rows); err != nil || len(remote) != 2 || remote[0].Speaker != "s1" || remote[1].Speaker != "s2" {
		t.Fatalf("rows %+v, err %v: want the live speakers s1 and s2", rows, err)
	}
}
