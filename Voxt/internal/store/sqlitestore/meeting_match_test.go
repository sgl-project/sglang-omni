package sqlitestore

import (
	"slices"
	"strings"
	"testing"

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
	tracks := map[store.SegmentSource][]store.MeetingSegment{
		store.SegmentMic:    {seg(store.SegmentMic, "new mic")},
		store.SegmentSystem: {seg(store.SegmentSystem, "new remote")},
	}
	before, original := read()
	if err := repo.UpdateSegmentTranslation(ctx, mt.Seq, original[1].Idx, "edited"); err != nil {
		t.Fatal(err)
	}
	if saved, err := repo.SaveMatchedTracks(ctx, before, original, tracks); err != nil || saved {
		t.Fatalf("stale transcript: saved=%v, err=%v", saved, err)
	}
	edited := slices.Clone(original)
	edited[1].Translation = "edited"
	if current, rows := read(); current != before || !slices.Equal(rows, edited) {
		t.Fatalf("stale write changed meeting: %+v %+v", current, rows)
	}

	// Fail on the second track, after the mic rows have already been replaced.
	if _, err := s.db.Execute(ctx, `CREATE TEMP TRIGGER reject_remote BEFORE INSERT ON meeting_segments
WHEN NEW.source = 'system' BEGIN SELECT RAISE(ABORT, 'remote insert failed'); END`); err != nil {
		t.Fatal(err)
	}
	if saved, err := repo.SaveMatchedTracks(ctx, before, edited, tracks); saved || err == nil || !strings.Contains(err.Error(), "remote insert failed") {
		t.Fatalf("expected second-track failure: saved=%v, err=%v", saved, err)
	}
	if current, rows := read(); current != before || !slices.Equal(rows, edited) {
		t.Fatalf("failed batch changed meeting: %+v %+v", current, rows)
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
