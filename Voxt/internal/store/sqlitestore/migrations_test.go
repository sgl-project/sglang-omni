package sqlitestore

import (
	"slices"
	"strconv"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestMigrationNumbering guards the numbering contract the migrator
// enforces: the embedded files are consecutive from 1. Migrations 9 and 10
// are the notes app name and the history reopen, shared with the notes and
// history changes byte for byte; 11 is the dictionary profiles, 12 is
// the Rewrite input box's typed text, 13 indexes that text for search and
// 14 is a meeting's own context and 15 allows imported recordings.
func TestMigrationNumbering(t *testing.T) {
	for i, m := range migrations {
		if m.version != i+1 {
			t.Fatalf("migration %d is missing", i+1)
		}
	}
	if Version() != 15 {
		t.Fatalf("schema version %d, want 15", Version())
	}
}

func TestImportModeSurvivesVersion14Upgrade(t *testing.T) {
	saved := migrations
	t.Cleanup(func() { migrations = saved })
	dir := t.TempDir()
	migrations = slices.Clone(saved[:14])
	s := openTest(t, dir)
	old, err := s.Meetings().CreateMeeting(ctx, store.Meeting{
		ID: "old", CreatedAt: time.Unix(1, 0).UTC(), Status: store.MeetingDone,
		Mode: store.MeetingModeMeeting, Context: "Preserve this context",
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Meetings().AppendSegments(ctx, old.Seq, []store.MeetingSegment{{
		Idx: -1, Source: store.SegmentSystem, Speaker: "s1", Text: "preserved speaker line", EndMS: 1000,
	}}); err != nil {
		t.Fatal(err)
	}
	if err := s.Close(); err != nil {
		t.Fatal(err)
	}

	migrations = saved
	s = openTest(t, dir)
	if v, _ := userVersion(ctx, s.db); v != 15 {
		t.Fatalf("user_version after import migration = %d", v)
	}
	imported, err := s.Meetings().CreateMeeting(ctx, store.Meeting{
		ID: "imported", CreatedAt: time.Unix(1, 0).UTC(), Status: store.MeetingDone,
		Mode: store.MeetingModeImport, Title: "Imported recording",
	})
	if err != nil {
		t.Fatalf("the upgraded table rejected an imported meeting: %v", err)
	}
	if err := s.Close(); err != nil {
		t.Fatal(err)
	}

	s = openTest(t, dir)
	old, oldSegments, err := s.Meetings().Meeting(ctx, old.ID)
	if err != nil || old.Context != "Preserve this context" || len(oldSegments) != 1 || oldSegments[0].Speaker != "s1" {
		t.Fatalf("old meeting after upgrade: %+v segments=%+v err=%v", old, oldSegments, err)
	}
	got, _, err := s.Meetings().Meeting(ctx, imported.ID)
	if err != nil || got.Mode != store.MeetingModeImport {
		t.Fatalf("imported meeting after reopen: %+v err=%v", got, err)
	}
	found, err := s.Meetings().ListMeetings(ctx, store.MeetingQuery{Search: "preserved speaker line"})
	if err != nil || len(found) != 1 || found[0].ID != old.ID {
		t.Fatalf("the migration did not preserve the search index: %+v err=%v", found, err)
	}
}

// TestCombinedUpgrade opens a database at each schema the merged tree can
// meet — 8 (before the notes, history and profile changes), 9 (notes app
// name), 10 (plus history reopen), 11 (dictionary profiles) — and migrates
// it to 15: every change's columns land and the old dictionary's terms move
// into the active Default profile. A typed Rewrite saved at 12 joins the
// search index, and a meeting recorded before 14 has no context of its own.
func TestCombinedUpgrade(t *testing.T) {
	for _, from := range []int{8, 9, 10, 11, 12, 13} {
		t.Run(strconv.Itoa(from), func(t *testing.T) {
			saved := migrations
			t.Cleanup(func() { migrations = saved })

			dir := t.TempDir()
			migrations = slices.Clone(saved[:from])
			s := openTest(t, dir)
			if v, _ := userVersion(ctx, s.db); v != from {
				t.Fatalf("user_version %d, want %d", v, from)
			}
			insertTerm := `INSERT INTO dictionary_terms (id, term, aliases, created_at, updated_at) VALUES ('t1', 'voxt', '["voxted"]', 1, 1)`
			if from >= 11 {
				insertTerm = `INSERT INTO dictionary_terms (profile_id, id, term, aliases, created_at, updated_at) VALUES ('default', 't1', 'voxt', '["voxted"]', 1, 1)`
			}
			if _, err := s.db.Execute(ctx, insertTerm); err != nil {
				t.Fatal(err)
			}
			if _, err := s.db.Execute(ctx, `INSERT INTO meetings (id, created_at, status, mode) VALUES ('old-meeting', 1, 'done', 'meeting')`); err != nil {
				t.Fatal(err)
			}
			if from == 12 {
				if _, err := s.db.Execute(ctx, `INSERT INTO history (id, kind, created_at, typed_text) VALUES ('typed-upgrade', 'rewrite', 1, 'upgrade-only-typed')`); err != nil {
					t.Fatal(err)
				}
			}
			s.Close()

			migrations = saved
			s = openTest(t, dir)
			if v, _ := userVersion(ctx, s.db); v != Version() {
				t.Fatalf("user_version %d, want %d", v, Version())
			}
			for table, cols := range map[string][]string{
				"notes":    {"app_name"},
				"history":  {"title", "replaces", "typed_text"},
				"meetings": {"context"},
			} {
				rows, err := s.db.Query(ctx, "PRAGMA table_info("+table+")")
				if err != nil {
					t.Fatal(err)
				}
				var have []string
				for _, r := range rows.Values {
					have = append(have, asString(r[1]))
				}
				for _, col := range cols {
					if !slices.Contains(have, col) {
						t.Errorf("%s has no %s column: %v", table, col, have)
					}
				}
			}
			terms, err := s.Dictionary().List(ctx, "")
			if err != nil {
				t.Fatal(err)
			}
			if len(terms) != 1 || terms[0].Term != "voxt" || !slices.Equal(terms[0].Aliases, []string{"voxted"}) {
				t.Errorf("terms after upgrade: %+v", terms)
			}
			profiles, err := s.Dictionary().Profiles(ctx)
			if err != nil {
				t.Fatal(err)
			}
			if len(profiles) != 1 || profiles[0].Name != "Default" || !profiles[0].Active {
				t.Errorf("profiles after upgrade: %+v", profiles)
			}
			if old, _, err := s.Meetings().Meeting(ctx, "old-meeting"); err != nil || old.Context != "" {
				t.Errorf("meeting after upgrade: context %q, error %v", old.Context, err)
			}
			if from == 12 {
				entries, err := s.History().List(ctx, store.HistoryQuery{Search: "upgrade-only-typed"})
				if err != nil || len(entries) != 1 || entries[0].ID != "typed-upgrade" {
					t.Errorf("typed text after upgrade: entries %+v, error %v", entries, err)
				}
			}
		})
	}
}
