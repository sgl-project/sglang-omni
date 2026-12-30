package meeting

import (
	"context"
	"slices"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

func TestVoiceFragmentIsolation(t *testing.T) {
	rows := []Segment{voiceTurn(0, "s1", 0, 4), voiceTurn(1, "s2", 3, 6)}
	rows[0].mtdAudio = mtdWindow{0, 4 * time.Second}
	rows[1].mtdAudio = mtdWindow{3 * time.Second, 8 * time.Second}
	audio := speechPCM(1700*time.Millisecond, asr.SampleRate)
	g := voiceGroup{rows: []int{1}, pcm: audio}
	fragments, samples := fragmentAudio([]voiceGroup{g}, rows, nil)
	if len(fragments) != 1 || len(samples) != 1 || len(samples[0]) != voiceMinimum || !slices.Equal(samples[0][:len(audio)], audio) || !slices.Equal(samples[0][len(audio):], make([]byte, voiceMinimum-len(audio))) {
		t.Fatal("fragment must use only its own side plus silence")
	}
	for _, tc := range []string{"silence", "too short", "no seam", "not final", "pooled"} {
		copyRows := slices.Clone(rows)
		part := g
		switch tc {
		case "silence":
			part.pcm = make([]byte, len(audio))
		case "too short":
			part.pcm = audio[:asr.BytesPerSecond]
		case "no seam":
			copyRows[1].mtdAudio = mtdWindow{}
		case "not final":
			copyRows[1].Final = false
		case "pooled":
			part.rows = []int{0, 1}
		}
		if f, _ := fragmentAudio([]voiceGroup{part}, copyRows, nil); len(f) != 0 {
			t.Fatal(tc)
		}
	}
}

func TestVoiceFragmentVotes(t *testing.T) {
	for _, tc := range []string{"valid", "same chunk", "strong rival", "claimed", "same batch", "overlap", "both compete", "weak"} {
		t.Run(tc, func(t *testing.T) {
			rows := []Segment{voiceTurn(0, "s1", 0, 4), voiceTurn(1, "s2", 4, 7), voiceTurn(2, "s3", 7, 10), voiceTurn(3, "s4", 10, 12), voiceTurn(3, "s5", 12, 14)}
			anchors := []voiceGroup{{batch: 0, chunk: 0, rows: []int{0}}, {batch: 1, chunk: 1, rows: []int{1}}, {batch: 2, chunk: 2, rows: []int{2}}}
			fragments := []voiceGroup{{batch: 3, chunk: 3, rows: []int{3}}}
			vs := []voiceVector{{1}, {.8, .6}, {0, 1}, {1}}
			labels := map[int]string{0: "s1", 1: "s1", 2: "s2"}
			switch tc {
			case "same chunk":
				anchors[1].chunk = 0
			case "strong rival":
				vs[2] = voiceVector{.8, .6}
			case "claimed":
				anchors[0].batch = 3
			case "same batch", "both compete":
				batch := 3
				if tc == "both compete" {
					batch = 4
					rows[4].Start = 11 * time.Second
				}
				fragments = append(fragments, voiceGroup{batch: batch, chunk: 3, rows: []int{4}})
				vs = append(vs, voiceVector{1})
			case "overlap":
				rows[1].End = 11 * time.Second
			case "weak":
				vs[1] = voiceVector{.55, .835}
			}
			matchVoiceFragments(labels, rows, anchors, fragments, vs)
			if (labels[3] == "s1") != (tc == "valid") || labels[4] != "" {
				t.Fatalf("labels=%v", labels)
			}
		})
	}
}

func TestVoiceOverlapBeforeAssignment(t *testing.T) {
	rows := []Segment{voiceTurn(0, "s1", 0, 5), voiceTurn(1, "s2", 4, 9)}
	m := VoiceModel{consent: t.Context(), encode: func(context.Context, [][]byte) ([]voiceVector, error) { return []voiceVector{{1}, {.8, .6}}, nil }}
	pcm := make([]byte, 9*asr.BytesPerSecond)
	for _, duplicate := range []bool{false, true} {
		if duplicate {
			rows[0].mtdAudio = mtdWindow{0, 5 * time.Second}
			rows[1].mtdAudio = mtdWindow{4 * time.Second, 9 * time.Second}
		}
		got, err := m.match(t.Context(), rows, pcm)
		if err != nil || len(got) != 2 || (got[0] == got[1]) != duplicate {
			t.Fatalf("duplicate=%v labels=%v err=%v", duplicate, got, err)
		}
	}
}

func TestVoiceMatchingReplacedBeforeSave(t *testing.T) {
	ctx, cfg, repo, mt, _ := overlapFixture(t, 2, 5, nil, nil)
	model := &VoiceModel{consent: ctx}
	cfg.VoiceModel = func() *VoiceModel { return &VoiceModel{consent: ctx} }
	v := voicePass{model: model, labels: map[int]string{0: "s9"}}
	done := map[Source][]Segment{SourceSystem: {{Speaker: "s1", Text: "hello", End: time.Second}}}
	if err := v.save(ctx, cfg, mt, nil, done); err != nil {
		t.Fatal(err)
	}
	_, rows, err := repo.Meeting(ctx, mt.ID)
	if err != nil || len(rows) != 1 || rows[0].Speaker != "s1" || done[SourceSystem][0].Speaker != "s1" {
		t.Fatal("stale proposal changed original")
	}
}
