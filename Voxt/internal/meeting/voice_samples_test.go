package meeting

import (
	"bytes"
	"context"
	"maps"
	"math"
	"slices"
	"strconv"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

func voiceTurn(chunk int, id string, start, end int) Segment {
	return Segment{Source: SourceSystem, Speaker: id, Start: time.Duration(start) * time.Second, End: time.Duration(end) * time.Second, mtdChunk: chunk, Text: "final", Final: true}
}

func TestVoiceExclusiveAudio(t *testing.T) {
	rows := []Segment{
		voiceTurn(0, "s1", 0, 6), voiceTurn(0, "s1", 1, 4),
		voiceTurn(0, "s2", 2, 3), voiceTurn(0, "", 4, 5),
		voiceTurn(1, "s1", 5, 12), voiceTurn(1, "", 8, 11),
		{Source: SourceMic, Speaker: "me", End: 10 * time.Second},
	}
	rows[4].mtdAudio = mtdWindow{5 * time.Second, 10 * time.Second}
	var pcm []byte
	for i := range 12 {
		pcm = append(pcm, bytes.Repeat([]byte{byte(i)}, asr.BytesPerSecond)...)
	}
	model := VoiceModel{consent: t.Context(), encode: func(_ context.Context, audio [][]byte) ([]voiceVector, error) {
		if len(audio) != 2 {
			t.Fatalf("groups %d", len(audio))
		}
		want := append(slices.Clone(pcm[:2*asr.BytesPerSecond]), pcm[3*asr.BytesPerSecond:4*asr.BytesPerSecond]...)
		if !bytes.Equal(audio[0], want) || !bytes.Equal(audio[1], pcm[6*asr.BytesPerSecond:8*asr.BytesPerSecond]) {
			t.Fatal("duplicate, mixed, or out-of-window audio entered encoder")
		}
		return []voiceVector{{1}, {1}}, nil
	}}
	got, err := model.match(t.Context(), rows, pcm)
	if err != nil || !maps.Equal(got, map[int]string{0: "s1", 1: "s1", 4: "s1"}) {
		t.Fatalf("got %v err=%v", got, err)
	}
}

func TestVoiceNoCleanEnrollment(t *testing.T) {
	rows := []Segment{voiceTurn(0, "s1", 0, 3), voiceTurn(0, "s2", 0, 3), voiceTurn(1, "s1", 4, 8)}
	model := VoiceModel{consent: t.Context(), encode: func(context.Context, [][]byte) ([]voiceVector, error) {
		t.Fatal("a fully mixed chunk should never enroll a speaker")
		return nil, nil
	}}
	got, err := model.match(t.Context(), rows, make([]byte, 8*asr.BytesPerSecond))
	if err != nil || got != nil {
		t.Fatalf("got %v err=%v", got, err)
	}
}

func TestVoiceRecoverMissingLabels(t *testing.T) {
	rows := []Segment{
		voiceTurn(0, "s1", 0, 3), voiceTurn(0, "s2", 3, 6),
		voiceTurn(1, "s2", 6, 9), voiceTurn(1, "", 9, 12),
		voiceTurn(1, "", 12, 14), voiceTurn(1, "", 14, 16),
		voiceTurn(1, "", 16, 19), voiceTurn(1, "", 18, 21),
		voiceTurn(1, "", 21, 22), voiceTurn(1, "", 22, 25),
		voiceTurn(1, "", 25, 28), voiceTurn(1, "", 28, 41),
		voiceTurn(1, "", 41, 44),
	}
	rows[9].Final = false
	rows[10].mtdAudio = mtdWindow{25 * time.Second, 28 * time.Second}
	before := slices.Clone(rows)
	model := VoiceModel{consent: t.Context(), encode: func(_ context.Context, audio [][]byte) ([]voiceVector, error) {
		if len(audio) != 7 {
			t.Fatalf("got %d groups, want 3 anchors and 4 isolated probes", len(audio))
		}
		return []voiceVector{
			{1}, {0, 1}, {1},
			{1},             // repeated, unambiguous
			{0, 1},          // only one supporting chunk
			{0.74, 0.67},    // close rival
			{0.69, 0, 0.73}, // below confidence floor
		}, nil
	}}
	got, err := model.match(t.Context(), rows, make([]byte, 44*asr.BytesPerSecond))
	if err != nil || !maps.Equal(got, map[int]string{0: "s1", 1: "s2", 2: "s1", 3: "s1"}) || !slices.Equal(rows, before) {
		t.Fatalf("got %v err=%v", got, err)
	}
}

func TestVoiceFragmentedChunk(t *testing.T) {
	var rows []Segment
	var vectors []voiceVector
	for i := range 20 {
		rows = append(rows, voiceTurn(i/10, "s"+strconv.Itoa(i%10+1), 2*i, 2*i+2))
		var v voiceVector
		v[(i+i/10)%10] = 1
		vectors = append(vectors, v)
	}
	model := VoiceModel{consent: t.Context(), encode: func(_ context.Context, audio [][]byte) ([]voiceVector, error) {
		if len(audio) != 20 {
			t.Fatalf("got %d voices", len(audio))
		}
		return vectors, nil
	}}
	got, err := model.match(t.Context(), rows, make([]byte, 40*asr.BytesPerSecond))
	if err != nil || len(got) != 20 {
		t.Fatalf("labels=%v err=%v", got, err)
	}
	for i := range 10 {
		if got[i] != rows[i].Speaker || got[10+i] != rows[(i+1)%10].Speaker {
			t.Fatalf("lost permutation %v", got)
		}
	}
}

func TestVoiceLongMeetingBudget(t *testing.T) {
	const count = 32
	var rows []Segment
	for i := range count {
		rows = append(rows, voiceTurn(i/16, "s"+strconv.Itoa(i%16+1), i*8, (i+1)*8))
	}
	pcm := make([]byte, count*8*asr.BytesPerSecond)
	for i := range pcm {
		pcm[i] = byte(i % 251)
	}
	started := time.Now()
	model := VoiceModel{consent: t.Context(), encode: func(ctx context.Context, audio [][]byte) ([]voiceVector, error) {
		deadline, ok := ctx.Deadline()
		expected := count * 5 * time.Second
		if !ok || deadline.Before(started.Add(expected)) || deadline.After(time.Now().Add(expected)) {
			t.Fatalf("deadline does not cover the encoded duration: %v", deadline)
		}
		if len(audio) != count {
			t.Fatalf("got %d groups", len(audio))
		}
		vectors := make([]voiceVector, count)
		for i, clip := range audio {
			want := 5 * asr.BytesPerSecond
			start := i*8*asr.BytesPerSecond + (8*asr.BytesPerSecond-want)/2
			if !bytes.Equal(clip, pcm[start:start+want]) {
				t.Fatal("expected centered samples")
			}
			vectors[i][i%16] = 1
		}
		return vectors, nil
	}}
	got, err := model.match(t.Context(), rows, pcm)
	if err != nil || len(got) != count || got[count-1] != "s16" {
		t.Fatalf("labels=%v err=%v", got, err)
	}
}

func TestVoiceFragmentedRejoinsAfterBoundary(t *testing.T) {
	// Nine labels in one request, but the late s9 sounds like the opening s1.
	// Two matches inside one request are not enough to fill the blank.
	var rows []Segment
	var vectors []voiceVector
	for i := range 9 {
		rows = append(rows, voiceTurn(0, "s"+strconv.Itoa(i+1), i*3, i*3+3))
		var v voiceVector
		v[i%8] = 1
		vectors = append(vectors, v)
	}
	rows = append(rows, voiceTurn(1, "s2", 27, 30), voiceTurn(1, "", 30, 33))
	vectors = append(vectors, voiceVector{0, 1}, voiceVector{1})
	model := VoiceModel{consent: t.Context(), encode: func(_ context.Context, audio [][]byte) ([]voiceVector, error) {
		if len(audio) != len(vectors) {
			t.Fatal("expected one vector per turn")
		}
		return vectors, nil
	}}
	got, err := model.match(t.Context(), rows, make([]byte, 33*asr.BytesPerSecond))
	if err != nil || got[0] != "s1" || got[8] != "s1" || got[9] != "s2" || got[10] != "" {
		t.Fatalf("labels=%v err=%v", got, err)
	}
}

func TestIndependentVoiceGroupLimit(t *testing.T) {
	rows := make([]Segment, 513)
	for i := range rows {
		rows[i] = voiceTurn(i, "s"+strconv.Itoa(i+1), i, i+1)
	}
	m := VoiceModel{consent: t.Context(), encode: func(context.Context, [][]byte) ([]voiceVector, error) {
		t.Fatal("encoded ineligible groups")
		return nil, nil
	}}
	if _, err := m.matchIndependent(t.Context(), rows[:512], nil); err != nil {
		t.Fatal(err)
	}
	if labels, err := m.matchIndependent(t.Context(), rows, nil); err == nil || len(labels) != 0 {
		t.Fatal("large meeting silently skipped", err)
	}
}

func TestVoiceEvidenceThresholds(t *testing.T) {
	groups := []voiceGroup{{chunk: 0, rows: []int{0}}, {chunk: 1, rows: []int{1}}, {chunk: 2, rows: []int{2}}}
	labels := map[int]string{0: "s1", 1: "s1", 2: "s2"}
	unit := func(s float64) voiceVector { return voiceVector{float32(s), float32(math.Sqrt(1 - s*s))} }
	for _, score := range []float64{.7199, .7201} {
		got := maps.Clone(labels)
		recoverVoiceLabels(got, []voiceProbe{{row: 3}}, groups, []voiceVector{{1}, {1}, {0, 0, 1}, unit(score)})
		if (got[3] == "s1") != (score > .72) {
			t.Fatalf("recovery at %.4f: %q", score, got[3])
		}
	}
	for _, lead := range []float64{.1299, .1301} {
		vectors := []voiceVector{unit(.70), unit(.70), unit(.70 - lead)}
		got := shortVoiceChoice(voiceVector{1}, labels, groups, vectors)
		if (got == "s1") != (lead > .13) {
			t.Fatalf("short vote with lead %.4f: %q", lead, got)
		}
	}
}
