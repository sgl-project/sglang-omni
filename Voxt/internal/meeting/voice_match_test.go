package meeting

import (
	"context"
	"errors"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

func TestVoiceAssignmentIsOneToOne(t *testing.T) {
	// Voice 1 can use either center, voice 2 can use only the first.
	centers := []voiceVector{{1}, {0, 1}}
	local := []voiceVector{{0.8, 0.6 + 0.01}, {1}}
	got := assignVoices(local, centers)
	if got != [8]int{2, 1} || assignVoices(local, centers[:1]) != [8]int{0, 1} {
		t.Fatalf("wrong global assignment: %v", got)
	}
}

func TestVoiceMatchingBoundaries(t *testing.T) {
	rows := []Segment{
		{Source: SourceMic, Speaker: "me", End: 10 * time.Second},
		{Source: SourceSystem, Speaker: "s1", End: time.Second},
		{Source: SourceSystem, Speaker: "s1", Start: time.Second, End: 2 * time.Second},
		{Source: SourceSystem, Speaker: "s2", End: time.Second},
		{Source: SourceSystem, Speaker: "s2", mtdChunk: 1, Start: 3 * time.Second, End: 18 * time.Second},
		{Source: SourceSystem, mtdChunk: 1, End: 20 * time.Second},
	}
	pcm := make([]byte, 20*asr.BytesPerSecond)
	permission, revoke := context.WithCancel(t.Context())
	defer revoke()
	calls := 0
	model := &VoiceModel{consent: permission, revoke: revoke, encode: func(_ context.Context, groups [][]byte) ([]voiceVector, error) {
		calls++
		if len(groups) != 2 || len(groups[0]) != 2*asr.BytesPerSecond || len(groups[1]) != 12*asr.BytesPerSecond {
			t.Fatal("expected two bounded groups, without mic, short or anonymous rows")
		}
		return []voiceVector{{1}, {1}}, nil
	}}
	got, err := model.match(t.Context(), rows, pcm)
	if err != nil || !maps.Equal(got, map[int]string{1: "s1", 2: "s1", 4: "s1"}) {
		t.Fatalf("labels=%v error=%v", got, err)
	}
	model.Revoke()
	if labels, _ := model.match(t.Context(), rows, pcm); labels != nil || calls != 1 {
		t.Fatal("revoked permission still used the model")
	}
}

func TestVoiceMatchingReprocess(t *testing.T) {
	for _, mode := range []string{"off", "on", "failed", "invalid", "partial", "revoked", "rename", "edit", "expire"} {
		t.Run(mode, func(t *testing.T) {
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
			d := &seqDiarizer{results: []asr.Result{first, second, first, second, first, second}}
			cfg.Diarizer = func(context.Context) (asr.Diarizer, error) { return d, nil }
			permission, revoke := context.WithCancel(ctx)
			defer revoke()
			names := map[string]string{"s1": "Ann", "s2": "Bob"}
			change := mode == "rename" || mode == "edit" || mode == "expire"
			if change {
				// Establish the numbered transcript the user is editing.
				if err := NewManager(cfg).Reprocess(ctx, mt.ID); err != nil {
					t.Fatal(err)
				}
			}
			_, before, err := repo.Meeting(ctx, mt.ID)
			if err != nil {
				t.Fatal(err)
			}
			calls := 0
			voice := &VoiceModel{consent: permission, revoke: revoke, encode: func(ctx context.Context, _ [][]byte) ([]voiceVector, error) {
				calls++
				switch mode {
				case "failed":
					return nil, errors.New("unavailable")
				case "invalid":
					return []voiceVector{{1}, {0, 1}, {float32(math.NaN())}, {1}}, nil
				case "partial":
					return []voiceVector{{1}}, nil
				case "revoked":
					revoke()
					<-ctx.Done()
				case "rename":
					if err := repo.RenameSpeakers(ctx, mt.ID, names); err != nil {
						t.Fatal(err)
					}
				case "edit":
					row := &before[len(before)-1]
					row.Text, row.Translation = "edited", "translated"
					if err := repo.UpdateSegmentTexts(ctx, mt.Seq, map[int]string{row.Idx: row.Text}); err != nil {
						t.Fatal(err)
					}
					if err := repo.UpdateSegmentTranslation(ctx, mt.Seq, row.Idx, row.Translation); err != nil {
						t.Fatal(err)
					}
				case "expire":
					current, _, err := repo.Meeting(ctx, mt.ID)
					if err != nil {
						t.Fatal(err)
					}
					current.Audio = ""
					if err := repo.UpdateMeeting(ctx, current); err != nil {
						t.Fatal(err)
					}
				}
				return []voiceVector{{1}, {0, 1}, {0, 1}, {1}}, nil
			}}
			cfg.VoiceModel = func() *VoiceModel {
				if mode == "off" {
					return nil
				}
				return voice
			}
			m := NewManager(cfg)
			if change {
				if err := m.Reprocess(ctx, mt.ID); !errors.Is(err, ErrFinalizeRetry) {
					t.Fatalf("expected a stale pass, got %v", err)
				}
				saved, rows, err := repo.Meeting(ctx, mt.ID)
				if err != nil || calls != 1 || !slices.Equal(rows, before) {
					t.Fatalf("stale pass replaced transcript: %v, calls=%d", err, calls)
				}
				if mode == "rename" && !maps.Equal(speakerNames(saved.Speakers), names) {
					t.Fatal("lost concurrent rename")
				}
				if mode == "expire" && saved.Audio != "" {
					t.Fatal("restored expired recording")
				}
				return
			}
			want := []string{"s1", "s2", "s1", "s2"}
			if mode == "on" {
				want = []string{"s1", "s2", "s2", "s1"}
			}
			for pass := 0; pass < 3; pass++ {
				if pass == 1 {
					if err := m.RenameSpeakers(ctx, mt.ID, names); err != nil {
						t.Fatal(err)
					}
				}
				if err := m.Reprocess(ctx, mt.ID); err != nil {
					t.Fatal(err)
				}
				saved, rows, err := repo.Meeting(ctx, mt.ID)
				remote := labeledSystemTrack(rows)
				if err != nil || len(remote) != 4 || pass > 0 && !maps.Equal(speakerNames(saved.Speakers), names) {
					t.Fatalf("pass %d: rows=%v names=%s error=%v", pass, remote, saved.Speakers, err)
				}
				for i, line := range remote {
					start := []int64{0, 3000, 121880, 124880}[i]
					if line.Speaker != want[i] || line.Text != d.results[i/2].Segments[i%2].Text || line.Start.Milliseconds() != start || line.End.Milliseconds() != start+2000 {
						t.Errorf("pass %d: row %d = %+v, want %s at %d", pass, i, line, want[i], start)
					}
				}
			}
			if mode == "off" && calls != 0 || mode != "off" && calls != 1 {
				t.Fatalf("encoder calls: %d", calls)
			}
		})
	}
}

func TestVoiceMatchingTrackFailure(t *testing.T) {
	for _, expire := range []bool{false, true} {
		ctx, cfg, repo, mt, _ := overlapFixture(t, 2, 5, []string{"replacement"}, nil)
		cfg.Settings = func() settings.Meeting { return settings.Meeting{Speakers: true} }
		cfg.VoiceModel = func() *VoiceModel { return &VoiceModel{consent: ctx} }
		if err := repo.AppendSegments(ctx, mt.Seq, []store.MeetingSegment{
			{Idx: 0, Source: store.SegmentMic, Text: "original", Translation: "saved"},
			{Idx: 1, Source: store.SegmentSystem, Speaker: "s1", Text: "remote"},
		}); err != nil {
			t.Fatal(err)
		}
		_, before, err := repo.Meeting(ctx, mt.ID)
		if err != nil {
			t.Fatal(err)
		}
		failed := errors.New("diarizer failed after mic transcription")
		cfg.Diarizer = func(context.Context) (asr.Diarizer, error) {
			if expire {
				current, _, err := repo.Meeting(ctx, mt.ID)
				if err != nil {
					t.Fatal(err)
				}
				current.Audio = ""
				if err := repo.UpdateMeeting(ctx, current); err != nil {
					t.Fatal(err)
				}
			}
			return nil, failed
		}
		if err := NewManager(cfg).Reprocess(ctx, mt.ID); !errors.Is(err, failed) {
			t.Fatalf("lost recognition error: %v", err)
		}
		saved, rows, err := repo.Meeting(ctx, mt.ID)
		if err != nil || !slices.Equal(rows, before) {
			t.Fatalf("partial save after track failure: %+v, err=%v", rows, err)
		}
		if expire {
			if saved.Audio != "" || !saved.AudioUntil.IsZero() || saved.Status != store.MeetingDone {
				t.Fatalf("restored expired recording: %+v", saved)
			}
		} else if saved.Audio != mt.Audio || saved.AudioUntil.IsZero() || saved.Status != store.MeetingInterrupted {
			t.Fatalf("missing retry recording: %+v", saved)
		}
	}
}

func TestVoiceModelRejectsWrongWeights(t *testing.T) {
	path := filepath.Join(t.TempDir(), "wrong.onnx")
	if err := os.WriteFile(path, []byte("wrong"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Truncate(path, 28281164); err != nil {
		t.Fatal(err)
	}
	if _, err := OpenVoiceModel(os.Args[0], path); err == nil {
		t.Fatal("accepted unverified model")
	}
}
