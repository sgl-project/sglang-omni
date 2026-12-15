package meeting

import (
	"context"
	"maps"
	"path/filepath"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

func TestAutomaticFinalPassWithLiveLabels(t *testing.T) {
	for _, mtd := range []bool{false, true} {
		t.Run(map[bool]string{false: "live", true: "live and MOSS"}[mtd], func(t *testing.T) {
			ctx := context.Background()
			m, file, _ := liveFixture(t, settings.MeetingTuning{})
			cfg := m.cfg
			cfg.Dir = t.TempDir()
			cfg.Settings = func() settings.Meeting { return settings.Meeting{LiveSpeakers: true, Speakers: mtd} }
			cfg.preserveLiveSpeakers = true
			cfg.VAD = wholeSpeech{}
			file.texts = []string{"local words"}
			d := &seqDiarizer{results: []asr.Result{{Segments: []asr.SpeakerSegment{
				{End: 5 * time.Second, Speaker: "S01", Text: "different words"},
			}}}}
			cfg.DiarizerReady = func() bool { return mtd }
			cfg.Diarizer = func(context.Context) (asr.Diarizer, error) { return d, nil }
			a := newArchive(filepath.Join(cfg.Dir, "live"))
			for _, src := range ModeMeeting.Sources() {
				if err := a.Write(src, tonePCMSamples(rateSamples(5*time.Second))); err != nil {
					t.Fatal(err)
				}
			}
			if err := a.Close(); err != nil {
				t.Fatal(err)
			}
			mt, err := cfg.Store.CreateMeeting(ctx, store.Meeting{
				ID: "live", Audio: "live", CreatedAt: time.Now(), DurationMS: 5000,
				Status: store.MeetingFinishing, Mode: store.MeetingModeMeeting,
			})
			if err != nil {
				t.Fatal(err)
			}
			original := []store.MeetingSegment{
				{MeetingSeq: mt.Seq, Source: store.SegmentSystem, Speaker: "s7", EndMS: 4000, Text: "remote", Translation: "远端", Final: true},
				{MeetingSeq: mt.Seq, Idx: 1, Source: store.SegmentSystem, StartMS: 4000, EndMS: 5000, Text: "reply", Final: true},
			}
			if err := cfg.Store.AppendSegments(ctx, mt.Seq, original); err != nil {
				t.Fatal(err)
			}
			if err := FinalizePass(ctx, cfg, mt, nil); err != nil {
				t.Fatal(err)
			}
			_, rows, err := cfg.Store.Meeting(ctx, mt.ID)
			if err != nil {
				t.Fatal(err)
			}
			if len(rows) != 3 || calls(file) != 1 || rows[2].Text != "local words" || rows[2].Speaker != "me" {
				t.Fatalf("microphone final pass: calls=%d rows=%+v", calls(file), rows)
			}
			if mtd {
				original[1].Speaker = "s7"
			}
			if (len(d.requests) == 1) != mtd || rows[0] != original[0] || rows[1] != original[1] {
				t.Fatalf("MOSS calls=%d, remote rows=%+v", len(d.requests), rows[:2])
			}
		})
	}
}

func TestReprocessDoesNotReuseAnOrphanedName(t *testing.T) {
	ctx := context.Background()
	m, _, _ := liveFixture(t, settings.MeetingTuning{})
	cfg := m.cfg
	cfg.Dir, cfg.VAD = t.TempDir(), wholeSpeech{}
	cfg.Settings = func() settings.Meeting { return settings.Meeting{Speakers: true} }
	d := &seqDiarizer{results: []asr.Result{{Segments: []asr.SpeakerSegment{
		{End: 5 * time.Second, Speaker: "S01", Text: "new voice"},
	}}}}
	cfg.Diarizer = func(context.Context) (asr.Diarizer, error) { return d, nil }
	a := newArchive(filepath.Join(cfg.Dir, "old"))
	if err := a.Write(SourceSystem, tonePCMSamples(rateSamples(5*time.Second))); err != nil {
		t.Fatal(err)
	}
	if err := a.Close(); err != nil {
		t.Fatal(err)
	}
	mt, err := cfg.Store.CreateMeeting(ctx, store.Meeting{
		ID: "old", Audio: "old", Status: store.MeetingFinishing, Mode: store.MeetingModeMeeting,
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := m.RenameSpeakers(ctx, mt.ID, map[string]string{"s1": "Pat"}); err != nil {
		t.Fatal(err)
	}
	if err := FinalizePass(ctx, cfg, mt, nil); err != nil {
		t.Fatal(err)
	}
	saved, rows, err := cfg.Store.Meeting(ctx, mt.ID)
	if err != nil || len(rows) != 1 || rows[0].Speaker == "" || speakerNames(saved.Speakers)[rows[0].Speaker] != "" {
		t.Fatalf("new voice inherited an old name: rows=%+v names=%s err=%v", rows, saved.Speakers, err)
	}
}

func TestReprocessKeepsNamesOnIdenticalOverlappingTurns(t *testing.T) {
	t.Run("whole milliseconds", func(t *testing.T) {
		checkOverlappingReplay(t, 2*time.Second, 2000)
	})
	t.Run("native fractional timestamp", func(t *testing.T) {
		// The native decoder's 2.01 seconds converts to 2,009,999,999 ns.
		seconds := 2.01
		checkOverlappingReplay(t, time.Duration(seconds*float64(time.Second)), 2009)
	})
}

func checkOverlappingReplay(t *testing.T, replyStart time.Duration, savedMS int64) {
	ctx, cfg, repo, mt, _ := overlapFixture(t, 2, 4, []string{"local", "local"}, nil)
	cfg.Privacy = func() settings.Privacy { return settings.Privacy{KeepHistory: true, KeepAudio: true} }
	cfg.Settings = func() settings.Meeting { return settings.Meeting{Speakers: true} }
	result := asr.Result{Segments: []asr.SpeakerSegment{
		{Speaker: "S02", End: 3 * time.Second, Text: "question"},
		{Speaker: "S01", Start: replyStart, End: 4 * time.Second, Text: "reply"},
	}}
	d := &seqDiarizer{results: []asr.Result{result, result}}
	cfg.Diarizer = func(context.Context) (asr.Diarizer, error) { return d, nil }
	original := []store.MeetingSegment{
		{MeetingSeq: mt.Seq, Source: store.SegmentSystem, Speaker: "s7", EndMS: 3000, Text: "question", Final: true},
		{MeetingSeq: mt.Seq, Idx: 1, Source: store.SegmentSystem, Speaker: "s8", StartMS: savedMS, EndMS: 4000, Text: "reply", Final: true},
	}
	if err := repo.AppendSegments(ctx, mt.Seq, original); err != nil {
		t.Fatal(err)
	}
	m := NewManager(cfg)
	names := map[string]string{"s7": "Ann", "s8": "Bob"}
	if err := m.RenameSpeakers(ctx, mt.ID, names); err != nil {
		t.Fatal(err)
	}
	for pass := range 2 {
		if err := m.Reprocess(ctx, mt.ID); err != nil {
			t.Fatal(err)
		}
		saved, rows, err := repo.Meeting(ctx, mt.ID)
		got := labeledSystemTrack(rows)
		if err != nil || len(got) != len(original) || !maps.Equal(speakerNames(saved.Speakers), names) {
			t.Fatalf("rows=%+v names=%s err=%v", rows, saved.Speakers, err)
		}
		for i, s := range got {
			want := original[i]
			if s.Speaker != want.Speaker || s.Text != want.Text || s.Start.Milliseconds() != want.StartMS || s.End.Milliseconds() != want.EndMS {
				t.Errorf("pass %d: got %+v, want %+v", pass, s, want)
			}
		}
	}
}

func TestSpeakerMatchCountsDistinctAudio(t *testing.T) {
	turn := func(start, end time.Duration) Segment {
		return Segment{Speaker: "s1", Start: start * time.Millisecond, End: end * time.Millisecond}
	}
	for _, tc := range []struct {
		name       string
		final, old []Segment
		global     bool
		want       string
	}{
		{"short repeat", []Segment{turn(0, 300), turn(10, 310)}, []Segment{turn(0, 310)}, false, ""},
		{"saved overlap", []Segment{turn(0, 1000)}, []Segment{turn(0, 450), turn(50, 500)}, false, ""},
		{"local half", []Segment{turn(0, 1000)}, []Segment{turn(0, 400), turn(100, 500)}, true, ""},
		{"repeated known", []Segment{turn(0, 1000), turn(0, 600)}, []Segment{turn(0, 700)}, false, ""},
		{"repeated unknown", []Segment{turn(0, 1000), turn(800, 1000)}, []Segment{turn(0, 800)}, false, "s1"},
		{"out of order", []Segment{turn(200, 500), turn(0, 300)}, []Segment{turn(0, 500)}, false, "s1"},
		{"disjoint", []Segment{turn(0, 250), turn(750, 1000)}, []Segment{turn(0, 1000)}, false, "s1"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var global map[string]string
			if tc.global {
				global = map[string]string{"s1": "s1"}
			}
			if got := matchedSpeakers(tc.final, tc.old, global)["s1"]; got != tc.want {
				t.Fatalf("matched %q, want %q", got, tc.want)
			}
		})
	}
}

func TestAnonymousWordingDoesNotRenameOtherSpeakers(t *testing.T) {
	old := []store.MeetingSegment{
		{Source: store.SegmentSystem, Speaker: "s7", EndMS: 2000, Text: "question", Final: true},
		{Source: store.SegmentSystem, Speaker: "s8", StartMS: 1000, EndMS: 3000, Text: "answer", Final: true},
		{Source: store.SegmentSystem, StartMS: 120000, EndMS: 125000, Text: "old ending", Final: true},
	}
	replay := labeledSystemTrack(old)
	replay[0].Speaker, replay[1].Speaker = "s1", "s2"
	replay[2].mtdChunk, replay[2].Text = 1, "new ending"
	keepLiveSpeakers(replay, SourceSystem, old, map[string]string{"s7": "Ann", "s8": "Bob"})
	if replay[0].Speaker != "s7" || replay[1].Speaker != "s8" || replay[2].Speaker != "" || replay[2].Text != "new ending" {
		t.Fatalf("anonymous edit changed speaker assignments or text: %+v", replay)
	}
}

func TestReplayOnlyRestoresRequestsOutsideEditedAudio(t *testing.T) {
	old := []store.MeetingSegment{
		{Source: store.SegmentSystem, Speaker: "s7", EndMS: 2000, Text: "question", Final: true},
		{Source: store.SegmentSystem, Speaker: "s8", StartMS: 1000, EndMS: 3000, Text: "answer", Final: true},
		{Source: store.SegmentSystem, Speaker: "s7", StartMS: 125000, EndMS: 127000, Text: "next question", Final: true},
	}
	for _, tc := range []struct {
		name    string
		next    mtdWindow
		restore bool
	}{
		{"no window", mtdWindow{}, false},
		{"shared input", mtdWindow{119 * time.Second, 130 * time.Second}, false},
		{"touching", mtdWindow{120 * time.Second, 130 * time.Second}, false},
		{"separate", mtdWindow{121 * time.Second, 130 * time.Second}, true},
		{"outside input", mtdWindow{121 * time.Second, 126 * time.Second}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			in := labeledSystemTrack(old)
			in[0].Speaker, in[1].Speaker, in[2].Speaker = "s1", "s2", "s1"
			in[0].mtdAudio, in[1].mtdAudio = mtdWindow{0, 120 * time.Second}, mtdWindow{0, 120 * time.Second}
			in[2].mtdChunk, in[2].mtdAudio, in[2].Text = 1, tc.next, "changed question"
			names := map[string]string{"s7": "Ann", "s8": "Bob"}
			keepLiveSpeakers(in, SourceSystem, old, names)
			if tc.restore && (in[0].Speaker != "s7" || in[1].Speaker != "s8") {
				t.Errorf("lost earlier speakers: %+v", in)
			}
			if !tc.restore && (names[in[0].Speaker] != "" || names[in[1].Speaker] != "") {
				t.Errorf("reused a name without separate audio: %+v", in)
			}
			if in[2].Text != "changed question" || in[2].Speaker != "s7" {
				t.Errorf("changed the duration match or new text: %+v", in[2])
			}
		})
	}
}

func TestReplayDoesNotResolveAmbiguousOverlaps(t *testing.T) {
	for _, tc := range []struct {
		name string
		edit func([]Segment, []store.MeetingSegment)
	}{
		{"changed words", func(s []Segment, _ []store.MeetingSegment) { s[0].Text += "?" }},
		{"lost label", func(s []Segment, _ []store.MeetingSegment) { s[2].Speaker = "" }},
		{"new label", func(_ []Segment, old []store.MeetingSegment) { old[2].Speaker = "" }},
		{"blank anonymous history", func(s []Segment, old []store.MeetingSegment) {
			s[2].Speaker, old[2].Speaker, old[2].Text = "", "", " "
		}},
		{"shifted", func(s []Segment, _ []store.MeetingSegment) { s[0].End += time.Millisecond }},
		{"previous millisecond", func(s []Segment, _ []store.MeetingSegment) { s[0].End -= time.Nanosecond }},
		{"same start", func(s []Segment, old []store.MeetingSegment) { s[1].Start, old[1].StartMS = 0, 0 }},
		{"same stored start", func(s []Segment, old []store.MeetingSegment) { s[1].Start, old[1].StartMS = time.Nanosecond, 0 }},
		{"shorter than stored", func(s []Segment, old []store.MeetingSegment) {
			s[1].Start = 200*time.Millisecond + time.Nanosecond
			s[1].End, old[1].EndMS = 700*time.Millisecond, 700
		}},
		{"merged", func(s []Segment, _ []store.MeetingSegment) { s[1].Speaker = s[0].Speaker }},
		{"split", func(s []Segment, _ []store.MeetingSegment) { s[2].Speaker = "s3" }},
		{"unfinished", func(_ []Segment, old []store.MeetingSegment) { old[0].Final = false }},
		{"repeated short reply", func(s []Segment, old []store.MeetingSegment) {
			s[0].End, old[0].EndMS = 300*time.Millisecond, 300
			s[2].Start, old[2].StartMS = 10*time.Millisecond, 10
			s[2].End, old[2].EndMS = 310*time.Millisecond, 310
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			old := []store.MeetingSegment{
				{Source: store.SegmentSystem, Speaker: "s7", EndMS: 1000, Text: "one", Final: true},
				{Source: store.SegmentSystem, Speaker: "s8", StartMS: 200, EndMS: 2000, Text: "two", Final: true},
				{Source: store.SegmentSystem, Speaker: "s7", StartMS: 1200, EndMS: 3000, Text: "three", Final: true},
			}
			s := labeledSystemTrack(old)
			s[0].Speaker, s[1].Speaker, s[2].Speaker = "s1", "s2", "s1"
			tc.edit(s, old)
			names := map[string]string{"s7": "Ann", "s8": "Bob"}
			keepLiveSpeakers(s, SourceSystem, old, names)
			for _, line := range s {
				if names[line.Speaker] != "" {
					t.Errorf("ambiguous turn inherited %s", line.Speaker)
				}
			}
		})
	}
}

func TestConflictingFinalSpeakersCannotInheritOneName(t *testing.T) {
	old := []store.MeetingSegment{{Source: store.SegmentSystem, Speaker: "s1", EndMS: 2000}}
	final := []Segment{{Speaker: "s2", End: time.Second}, {Speaker: "s3", Start: time.Second, End: 2 * time.Second}}
	keepLiveSpeakers(final, SourceSystem, old, nil)
	if final[0].Speaker != "s2" || final[1].Speaker != "s3" {
		t.Fatalf("competing speakers inherited a live identity: %+v", final)
	}
}

func TestReusedNumberNeedsEvidenceInEachChunk(t *testing.T) {
	names := map[string]string{"s7": "Pat", "s8": "Reserved"}
	for _, tc := range []struct {
		knownMS int64
		want    string
	}{
		{0, "s9"},    // the first chunk accounts for 90% of the labeled duration
		{499, "s9"},  // too short to confirm
		{500, "s9"},  // half the new chunk is unknown
		{501, "s7"},  // the local evidence covers a majority
		{750, "s7"},  // sparse locally, corroborated across both chunks
		{1000, "s7"}, // unchanged numbering
	} {
		old := []store.MeetingSegment{{Source: store.SegmentSystem, Speaker: "s7", EndMS: 9000, Final: true}}
		if tc.knownMS > 0 {
			old = append(old, store.MeetingSegment{
				Source: store.SegmentSystem, Speaker: "s7", StartMS: 120000, EndMS: 120000 + tc.knownMS, Final: true,
			})
		}
		final := []Segment{
			{Speaker: "s1", End: 9 * time.Second},
			{Speaker: "s1", mtdChunk: 1, Start: 120 * time.Second, End: 121 * time.Second},
			{Text: "unlabeled fallback", Start: 238 * time.Second, End: 245 * time.Second},
		}
		keepLiveSpeakers(final, SourceSystem, old, names)
		if final[0].Speaker != "s7" || final[1].Speaker != tc.want || final[2].Speaker != "" {
			t.Errorf("%d ms local evidence: %+v", tc.knownMS, final)
		}
	}
}

func TestMissingSpeakerLabelsRequireOneCoveringTurn(t *testing.T) {
	live := []store.MeetingSegment{
		{Idx: 0, Source: store.SegmentMic, EndMS: 1000},
		{Idx: 1, Source: store.SegmentSystem, EndMS: 1000, Speaker: "s7"},
		{Idx: 2, Source: store.SegmentSystem, EndMS: 400},
		{Idx: 3, Source: store.SegmentSystem, EndMS: 1000},
		{Idx: 4, Source: store.SegmentSystem, StartMS: 500, EndMS: 1500},
		{Idx: 5, Source: store.SegmentSystem, StartMS: 1000, EndMS: 2000},
		{Idx: 6, Source: store.SegmentSystem, StartMS: 1500, EndMS: 2000}, // fully covered by both voices
	}
	turns := []Segment{
		{End: time.Second, Speaker: "s1"},
		{Start: time.Second, End: 2 * time.Second, Speaker: "s2"},
		{Start: 1500 * time.Millisecond, End: 2 * time.Second, Speaker: "s3"},
	}
	if got := missingSpeakerLabels(live, turns); len(got) != 1 || got[3] != "s1" {
		t.Fatalf("unexpected repairs: %v", got)
	}
}
