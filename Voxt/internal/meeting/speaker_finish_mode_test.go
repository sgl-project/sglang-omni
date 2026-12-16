package meeting

import (
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

func TestFinishInSubtitlesAfterLiveNumbering(t *testing.T) {
	for _, tc := range []struct {
		name  string
		mode  Mode
		voice string
	}{
		{"numbered meeting", ModeMeeting, "s7"},
		{"unnumbered meeting", ModeMeeting, ""},
		{"subtitles only", ModeSubtitles, ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cfg, repo, mt, _ := overlapFixture(t, 2, 2, nil, []string{"new words", "new words"})
			cfg.Settings = func() settings.Meeting { return settings.Meeting{NoAutoSummary: true} }
			cfg.Privacy = func() settings.Privacy { return settings.Privacy{KeepHistory: true, KeepAudio: true} }
			old := store.MeetingSegment{MeetingSeq: mt.Seq, Source: store.SegmentSystem, Speaker: tc.voice,
				Text: "we have enough words to save this meeting", Translation: "译文", EndMS: 2000, Final: true}
			if err := repo.AppendSegments(ctx, mt.Seq, []store.MeetingSegment{old}); err != nil {
				t.Fatal(err)
			}
			m := NewManager(cfg)
			m.id, m.seq, m.mode, m.state = mt.ID, mt.Seq, tc.mode, StateRecording
			m.timeline = newTimeline(m.cfg.Now, mt.CreatedAt)
			m.snap = Snapshot{ID: mt.ID, Mode: tc.mode, Started: mt.CreatedAt, State: StateRecording, Segments: []Segment{storeSegmentToMeeting(old)}}
			if tc.voice != "" {
				if err := m.RenameSpeakers(ctx, mt.ID, map[string]string{tc.voice: "Pat"}); err != nil {
					t.Fatal(err)
				}
			}
			if tc.mode == ModeMeeting {
				if err := m.SetMode(ctx, mt.ID, ModeSubtitles); err != nil {
					t.Fatal(err)
				}
			}
			ended := make(chan State, 1)
			cancel := m.Subscribe(func(s Snapshot) {
				if s.State == StateIdle || s.State == StateInterrupted || s.State == StateAsking {
					ended <- s.State
				}
			})
			defer cancel()
			if err := m.Finish(ctx, mt.ID); err != nil {
				t.Fatal(err)
			}
			select {
			case state := <-ended:
				if state != StateIdle {
					t.Fatalf("finished in %v", state)
				}
			case <-time.After(5 * time.Second):
				t.Fatal("finish did not notify")
			}
			saved, rows, err := repo.Meeting(ctx, mt.ID)
			rows = systemRows(rows) // Subtitles hear the microphone too (12-16)
			if err != nil || saved.Status != store.MeetingDone || saved.Mode != store.MeetingModeSubtitles || len(rows) != 1 || rows[0].Source != store.SegmentSystem {
				t.Fatalf("mode=%v rows=%+v err=%v", saved.Mode, rows, err)
			}
			if tc.voice == "" {
				if rows[0].Text != "new words" || rows[0].Speaker != "" {
					t.Fatalf("plain subtitles: %+v", rows[0])
				}
				return
			}
			if rows[0] != old || speakerNames(saved.Speakers)[tc.voice] != "Pat" {
				t.Fatalf("lost live subtitle: %+v names=%s", rows[0], saved.Speakers)
			}
			if err := NewManager(cfg).Reprocess(ctx, mt.ID); err != nil {
				t.Fatal(err)
			}
			_, rows, err = repo.Meeting(ctx, mt.ID)
			rows = systemRows(rows)
			if err != nil || len(rows) != 1 || rows[0].Text != "new words" || rows[0].Speaker != tc.voice {
				t.Fatalf("explicit retranscription: %+v err=%v", rows, err)
			}
		})
	}
}

func systemRows(rows []store.MeetingSegment) []store.MeetingSegment {
	var out []store.MeetingSegment
	for _, r := range rows {
		if r.Source == store.SegmentSystem {
			out = append(out, r)
		}
	}
	return out
}
