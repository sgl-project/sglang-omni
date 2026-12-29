package meeting

import (
	"context"
	"errors"
	"maps"
	"slices"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

func TestReprocessSpeakerEdits(t *testing.T) {
	for _, change := range []string{"failure", "first name", "rename", "correction", "expiry"} {
		t.Run(change, func(t *testing.T) {
			ctx, cfg, repo, mt, _ := overlapFixture(t, 2, 5, []string{"replacement", "replacement"}, nil)
			cfg.Settings = func() settings.Meeting { return settings.Meeting{Speakers: true} }
			cfg.Privacy = func() settings.Privacy { return settings.Privacy{KeepHistory: true, KeepAudio: true} }
			before := []store.MeetingSegment{
				{MeetingSeq: mt.Seq, Idx: 0, Source: store.SegmentMic, Text: "original", Translation: "saved", EndMS: 1000, Final: true},
				{MeetingSeq: mt.Seq, Idx: 1, Source: store.SegmentSystem, Speaker: "s1", Text: "remote", EndMS: 2000, Final: true},
			}
			if err := repo.AppendSegments(ctx, mt.Seq, before); err != nil {
				t.Fatal(err)
			}
			names := map[string]string{}
			if change != "first name" {
				// A past pass dropped the only line for s2. Its name is still reserved.
				names["s1"], names["s2"] = "Pat", "Sam"
				if err := repo.RenameSpeakers(ctx, mt.ID, names); err != nil {
					t.Fatal(err)
				}
			}
			failed := errors.New("remote transcription failed")
			want := ErrFinalizeRetry
			if change == "failure" {
				want = failed
			}
			result := asr.Result{Segments: []asr.SpeakerSegment{
				{Speaker: "S07", End: 2 * time.Second, Text: "remote"},
				{Speaker: "S08", Start: 3 * time.Second, End: 5 * time.Second, Text: "new voice"},
			}}
			d := &seqDiarizer{results: []asr.Result{result, result}}
			retry := false
			cfg.Diarizer = func(context.Context) (asr.Diarizer, error) {
				if retry {
					return d, nil
				}
				switch change {
				case "failure":
					return nil, failed
				case "first name", "rename":
					names["s1"] = "Leslie"
					if err := repo.RenameSpeakers(ctx, mt.ID, names); err != nil {
						t.Fatal(err)
					}
				case "correction":
					before[1].Text = "user edit"
					if err := repo.UpdateSegmentTexts(ctx, mt.Seq, map[int]string{1: before[1].Text}); err != nil {
						t.Fatal(err)
					}
				case "expiry":
					current, _, err := repo.Meeting(ctx, mt.ID)
					if err != nil {
						t.Fatal(err)
					}
					current.Audio = ""
					if err := repo.UpdateMeeting(ctx, current); err != nil {
						t.Fatal(err)
					}
				}
				return d, nil
			}
			m := NewManager(cfg)
			err := m.Reprocess(ctx, mt.ID)
			saved, rows, readErr := repo.Meeting(ctx, mt.ID)
			if !errors.Is(err, want) || readErr != nil || !slices.Equal(rows, before) || !maps.Equal(speakerNames(saved.Speakers), names) {
				t.Fatalf("reprocess=%v read=%v rows=%+v names=%s", err, readErr, rows, saved.Speakers)
			}
			if change == "expiry" {
				if saved.Audio != "" || saved.Status != store.MeetingDone {
					t.Fatal("restored expired audio")
				}
				return
			}
			if saved.Status != store.MeetingInterrupted || saved.Audio != mt.Audio {
				t.Fatal("lost the retry recording")
			}
			retry = true
			if err := m.Reprocess(ctx, mt.ID); err != nil {
				t.Fatal(err)
			}
			saved, rows, readErr = repo.Meeting(ctx, mt.ID)
			remote := labeledSystemTrack(rows)
			if readErr != nil || saved.Status != store.MeetingDone || !maps.Equal(speakerNames(saved.Speakers), names) ||
				len(rows) != 3 || rows[0].Source != store.SegmentMic || rows[0].Text != "replacement" ||
				len(remote) != 2 || remote[0].Speaker != "s1" || remote[1].Speaker == "" || names[remote[1].Speaker] != "" {
				t.Fatalf("retry: transcript=%+v names=%s err=%v", rows, saved.Speakers, readErr)
			}
		})
	}
}
