package meeting

import (
	"context"
	"path/filepath"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
)

// A name typed during the meeting shows at once, survives what the meeting
// window reads, and is stored; a finished meeting can be renamed again later.
func TestRenameSpeakersDuringAndAfter(t *testing.T) {
	ctx := context.Background()
	db, err := sqlitestore.Open(ctx, filepath.Join(t.TempDir(), "db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	row, err := db.Meetings().CreateMeeting(ctx, store.Meeting{ID: "names", Mode: store.MeetingModeMeeting, Status: store.MeetingRecording})
	if err != nil {
		t.Fatal(err)
	}
	now := time.Unix(1700000003, 0)
	m := NewManager(Config{Store: db.Meetings(), Now: func() time.Time { return now }})
	m.id, m.seq, m.mode, m.state = "names", row.Seq, ModeMeeting, StateRecording
	m.snap = Snapshot{ID: "names", State: StateRecording, Segments: []Segment{{ID: "a", Source: SourceSystem, Speaker: "s1", Start: 0, End: time.Second, Text: "Hello."}}}
	m.timeline = newTimeline(m.cfg.Now, now.Add(-10*time.Second))
	var notified []Snapshot
	m.Subscribe(func(s Snapshot) { notified = append(notified, s) })

	if err := m.RenameSpeakers(ctx, "names", map[string]string{"s1": "  王芳  ", "me": "ignored"}); err != nil {
		t.Fatal(err)
	}
	if got := notified[len(notified)-1].Speakers; got["s1"] != "王芳" || got["me"] != "" {
		t.Fatalf("live names: %v", got)
	}
	at := time.Duration(0)
	m.ObserveSpeakers("names", SpeakerObservation{Active: []string{"Bob"}, At: &at})
	if got := m.Current().Speakers["s1"]; got != "王芳" {
		t.Fatalf("the meeting window replaced a typed name: %q", got)
	}
	stored, _, err := db.Meetings().Meeting(ctx, "names")
	if err != nil || speakerNames(stored.Speakers)["s1"] != "王芳" {
		t.Fatalf("stored names %q: %v", stored.Speakers, err)
	}

	// After the meeting: rename and clear on the stored row.
	m.mu.Lock()
	m.state = StateIdle
	m.mu.Unlock()
	if err := m.RenameSpeakers(ctx, "names", map[string]string{"s1": "", "s2": "Li Lei"}); err != nil {
		t.Fatal(err)
	}
	stored, _, err = db.Meetings().Meeting(ctx, "names")
	names := speakerNames(stored.Speakers)
	if err != nil || names["s1"] != "" || names["s2"] != "Li Lei" {
		t.Fatalf("names after the meeting %q: %v", stored.Speakers, err)
	}
	if err := m.RenameSpeakers(ctx, "missing", map[string]string{"s1": "X"}); err == nil {
		t.Fatal("renamed a meeting that does not exist")
	}
}
