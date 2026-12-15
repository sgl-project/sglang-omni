package sqlitestore

import (
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

func TestSaveMatchedTracks(t *testing.T) {
	ctx := t.Context()
	s := openTest(t, t.TempDir())
	repo := s.Meetings()
	mt := meetingID("matched")
	mt.Status = store.MeetingFinishing
	mt, err := repo.CreateMeeting(ctx, mt)
	if err != nil {
		t.Fatal(err)
	}
	if err := repo.AppendSegments(ctx, mt.Seq, []store.MeetingSegment{
		seg(store.SegmentMic, "original mic"), seg(store.SegmentSystem, "original remote"),
	}); err != nil {
		t.Fatal(err)
	}
	read := func() (store.Meeting, []store.MeetingSegment) {
		t.Helper()
		m, rows, err := repo.Meeting(ctx, mt.ID)
		if err != nil {
			t.Fatal(err)
		}
		return m, rows
	}
	tracks := map[store.SegmentSource]store.MatchedTrack{
		store.SegmentMic:    {Rows: []store.MeetingSegment{seg(store.SegmentMic, "new mic")}},
		store.SegmentSystem: {Rows: []store.MeetingSegment{seg(store.SegmentSystem, "new remote")}},
	}
	before, original := read()
	if err := repo.UpdateSegmentTexts(ctx, mt.Seq, map[int]string{original[1].Idx: "edited"}); err != nil {
		t.Fatal(err)
	}
	if saved, err := repo.SaveMatchedTracks(ctx, before, original, tracks); err != nil || saved {
		t.Fatalf("stale transcript: saved=%v, err=%v", saved, err)
	}
	edited := slices.Clone(original)
	edited[1].Text = "edited"
	if current, rows := read(); current != before || !slices.Equal(rows, edited) {
		t.Fatalf("stale write changed meeting: %+v %+v", current, rows)
	}

	// Fail on the second track, after the mic rows have already been replaced.
	if _, err := s.db.Execute(ctx, `CREATE TEMP TRIGGER reject_remote BEFORE INSERT ON meeting_segments
WHEN NEW.source = 'system' BEGIN SELECT RAISE(ABORT, 'remote insert failed'); END`); err != nil {
		t.Fatal(err)
	}
	remote := tracks[store.SegmentSystem]
	for _, labels := range []map[int]string{{edited[1].Idx: "s7"}, nil} {
		remote.LiveLabels = labels
		tracks[store.SegmentSystem] = remote
		if saved, err := repo.SaveMatchedTracks(ctx, before, edited, tracks); saved || err == nil || !strings.Contains(err.Error(), "remote insert failed") {
			t.Fatalf("expected second-track failure: saved=%v, err=%v", saved, err)
		}
		if current, rows := read(); current != before || !slices.Equal(rows, edited) {
			t.Fatalf("failed batch changed meeting: %+v %+v", current, rows)
		}
	}
	if _, err := s.db.Execute(ctx, `DROP TRIGGER temp.reject_remote`); err != nil {
		t.Fatal(err)
	}
	if saved, err := repo.SaveMatchedTracks(ctx, before, edited, tracks); err != nil || !saved {
		t.Fatalf("retry: saved=%v, err=%v", saved, err)
	}
	if current, rows := read(); current.Status != store.MeetingDone || len(rows) != 2 || rows[0].Text != "new mic" || rows[1].Text != "new remote" {
		t.Fatalf("retry did not replace both tracks: %+v %+v", current, rows)
	}
}

func TestSaveMatchedTracksRejectsStalePass(t *testing.T) {
	ctx := t.Context()
	repo := openTest(t, t.TempDir()).Meetings()
	mt := meetingID("stale")
	mt.Status = store.MeetingFinishing
	mt, err := repo.CreateMeeting(ctx, mt)
	if err != nil {
		t.Fatal(err)
	}
	if err := repo.AppendSegments(ctx, mt.Seq, []store.MeetingSegment{seg(store.SegmentMic, "old")}); err != nil {
		t.Fatal(err)
	}
	before, rows, err := repo.Meeting(ctx, mt.ID)
	if err != nil || len(rows) != 1 {
		t.Fatalf("snapshot: %v, %v", rows, err)
	}
	tracks := map[store.SegmentSource]store.MatchedTrack{
		store.SegmentMic: {Rows: []store.MeetingSegment{seg(store.SegmentMic, "new")}},
	}
	if err := repo.UpdateSegmentTexts(ctx, mt.Seq, map[int]string{rows[0].Idx: ""}); err != nil {
		t.Fatal(err)
	}
	if saved, err := repo.SaveMatchedTracks(ctx, before, rows, tracks); saved || err != nil {
		t.Fatalf("deleted row: saved=%v err=%v", saved, err)
	}
	mt.Status = store.MeetingDone
	if err := repo.UpdateMeeting(ctx, mt); err != nil {
		t.Fatal(err)
	}
	if saved, err := repo.SaveMatchedTracks(ctx, before, nil, tracks); saved || err != nil {
		t.Fatalf("changed status: saved=%v err=%v", saved, err)
	}
	if current, rows, err := repo.Meeting(ctx, mt.ID); err != nil || current.Status != store.MeetingDone || len(rows) != 0 {
		t.Fatalf("stale pass restored a deleted row: %+v %v %v", current, rows, err)
	}
}

func TestInterruptMatchingKeepsDeletionDeadline(t *testing.T) {
	ctx := t.Context()
	repo := openTest(t, t.TempDir()).Meetings()
	mt := meetingID("deadline")
	mt.Status = store.MeetingFinishing
	mt.AudioUntil = mt.CreatedAt.Add(time.Hour)
	mt, err := repo.CreateMeeting(ctx, mt)
	if err != nil {
		t.Fatal(err)
	}
	if err := repo.InterruptMatching(ctx, mt, mt.AudioUntil.Add(time.Hour)); err != nil {
		t.Fatal(err)
	}
	saved, _, err := repo.Meeting(ctx, mt.ID)
	if err != nil || saved.Status != store.MeetingInterrupted || !saved.AudioUntil.Equal(mt.AudioUntil) {
		t.Fatalf("unexpected retry deadline: %+v, err=%v", saved, err)
	}
}
