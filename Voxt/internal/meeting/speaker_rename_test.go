package meeting

import (
	"context"
	"path/filepath"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
)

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
	m.snap = Snapshot{ID: "names", State: StateRecording, Segments: []Segment{
		{ID: "a", Source: SourceSystem, Speaker: "s1", End: 4 * time.Second, Text: "Hello."},
		{ID: "b", Source: SourceSystem, Speaker: "s1", Start: 5 * time.Second, End: 9 * time.Second, Text: "Hello again."},
	}}
	m.timeline = newTimeline(m.cfg.Now, now)
	var notified []Snapshot
	m.Subscribe(func(s Snapshot) { notified = append(notified, s) })

	if err := m.RenameSpeakers(ctx, "names", map[string]string{"s1": "  王芳  ", "me": "ignored", "~2": "temporary"}); err != nil {
		t.Fatal(err)
	}
	if err := m.RenameSpeakers(ctx, "names", map[string]string{"s1": "two\nlines"}); err == nil {
		t.Fatal("invalid name cleared a typed name")
	}
	if err := m.RenameSpeakers(ctx, "names", map[string]string{"s1": "partial", "s2": "  "}); err == nil {
		t.Fatal("invalid batch was accepted")
	}
	if err := m.RenameSpeakers(ctx, "names", map[string]string{"s01": "bad", "s0": "bad", "s+2": "bad", "x": "bad"}); err != nil {
		t.Fatal(err)
	}
	if got := notified[len(notified)-1].Speakers; got["s1"] != "王芳" || len(got) != 1 {
		t.Fatalf("live names: %v", got)
	}
	stored, _, err := db.Meetings().Meeting(ctx, "names")
	if err != nil || speakerNames(stored.Speakers)["s1"] != "王芳" || len(speakerNames(stored.Speakers)) != 1 {
		t.Fatalf("stored names %q: %v", stored.Speakers, err)
	}
	m.id = "missing"
	count := len(notified)
	if err := m.RenameSpeakers(ctx, m.id, map[string]string{"s1": "unsaved"}); err == nil || len(notified) != count || m.Current().Speakers["s1"] != "王芳" {
		t.Fatal("a failed database update published a live name")
	}
	m.id = "names"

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

func TestSpeakerNamesSurviveInterruptionAndLateSummary(t *testing.T) {
	ctx := context.Background()
	m, _, _ := liveFixture(t, settings.MeetingTuning{})
	row, err := m.cfg.Store.CreateMeeting(ctx, store.Meeting{ID: "call", Mode: store.MeetingModeMeeting, Status: store.MeetingRecording})
	if err != nil {
		t.Fatal(err)
	}
	m.id, m.seq, m.state, m.mode = row.ID, row.Seq, StateRecording, ModeMeeting
	m.timeline = newTimeline(m.cfg.Now, m.cfg.Now())
	m.snap = Snapshot{ID: row.ID, State: StateRecording, Speakers: map[string]string{"s1": "Alex"}}
	run := newVoiceRun(&voiceTestModel{ready: make(chan struct{})}, nil, nil)
	defer run.close()
	m.voice = run
	m.inputs.spans = [][2]int64{{10, 120}}
	if err := m.interrupt(ctx, row.ID); err != nil {
		t.Fatal(err)
	}
	select {
	case <-run.done:
	default:
		t.Error("speaker worker still loading after interrupt")
	}
	before, _, err := m.cfg.Store.Meeting(ctx, row.ID)
	if before.VoiceInputs != "[[10,120]]" {
		t.Errorf("lost input intervals: %q", before.VoiceInputs)
	}
	if err != nil || speakerNames(before.Speakers)["s1"] != "Alex" {
		t.Errorf("interrupted: %q %v", before.Speakers, err)
	}
	if err := m.RenameSpeakers(ctx, row.ID, map[string]string{"s1": "", "s2": "Pat"}); err != nil {
		t.Fatal(err)
	}
	before.DurationMS = 5000
	if err := m.cfg.Store.UpdateMeeting(ctx, before); err != nil {
		t.Fatal(err)
	}
	after, _, err := m.cfg.Store.Meeting(ctx, row.ID)
	names := speakerNames(after.Speakers)
	if err != nil || names["s1"] != "" || names["s2"] != "Pat" || after.DurationMS != before.DurationMS {
		t.Fatalf("stale metadata overwrote a rename: %+v %v", after, err)
	}
}

func TestIndependentRenamesSurviveEndOfRecording(t *testing.T) {
	ctx := context.Background()
	m, _, _ := liveFixture(t, settings.MeetingTuning{})
	row, err := m.cfg.Store.CreateMeeting(ctx, store.Meeting{ID: "call", Mode: store.MeetingModeMeeting, Status: store.MeetingRecording})
	if err != nil {
		t.Fatal(err)
	}
	errs := make(chan error, 2)
	for voice, name := range map[string]string{"s1": "Pat", "s2": "Lee", "s4": ""} {
		go func() { errs <- m.RenameSpeakers(ctx, row.ID, map[string]string{voice: name}) }()
	}
	for range 3 {
		if err := <-errs; err != nil {
			t.Fatal(err)
		}
	}
	row.Status, row.Speakers = store.MeetingDone, `{"s1":"stale","s3":"Alex","s4":"cleared"}`
	if err := m.cfg.Store.UpdateMeeting(ctx, row); err != nil {
		t.Fatal(err)
	}
	got, _, err := m.cfg.Store.Meeting(ctx, row.ID)
	names := speakerNames(got.Speakers)
	if err != nil || names["s1"] != "Pat" || names["s2"] != "Lee" || names["s3"] != "Alex" || names["s4"] != "" {
		t.Fatalf("merged names: %v %v", names, err)
	}
}
