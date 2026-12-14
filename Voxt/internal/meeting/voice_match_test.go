package meeting

import (
	"context"
	"errors"
	"maps"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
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
	for _, mode := range []string{"off", "on", "failed", "invalid", "partial", "revoked"} {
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
			want := []string{"s1", "s2", "s1", "s2"}
			if mode == "on" {
				want = []string{"s1", "s2", "s2", "s1"}
			}
			names := map[string]string{"s1": "Ann", "s2": "Bob"}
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
