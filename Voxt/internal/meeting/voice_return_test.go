package meeting

import (
	"context"
	"fmt"
	"slices"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

func TestVoiceReturnBudgetAndAttribution(t *testing.T) {
	for _, mode := range []string{"short", "standard", "singleton", "distractor", "silent", "collision", "overlap", "partial", "revoke"} {
		t.Run(mode, func(t *testing.T) {
			var rows []Segment
			for i := range 6 {
				r := voiceTurn(i/2, fmt.Sprintf("s%d", i+1), 6*i, 6*i+6)
				r.mtdAudio = mtdWindow{time.Duration(i/2) * 12 * time.Second, time.Duration(i/2+1) * 12 * time.Second}
				rows = append(rows, r)
			}
			last := voiceTurn(3, "s7", 36, 37)
			last.mtdAudio = mtdWindow{36 * time.Second, 42 * time.Second}
			switch mode {
			case "singleton":
				last.End = 39 * time.Second
			case "overlap":
				// Unrelated simultaneous speech occupies the final 100 ms.
				r := voiceTurn(3, "s8", 36, 39)
				r.Start += 900 * time.Millisecond
				r.mtdAudio = last.mtdAudio
				rows = append(rows, r)
			case "collision":
				last.mtdChunk = 2
			}
			rows = append(rows, last)
			before := slices.Clone(rows)
			pcm := speechPCM(42*time.Second, asr.SampleRate)
			if mode == "silent" {
				clear(pcm[36*asr.BytesPerSecond:])
			}
			consent, revoke := context.WithCancel(t.Context())
			defer revoke()
			calls := 0
			m := VoiceModel{consent: consent, encode: func(ctx context.Context, audio [][]byte) ([]voiceVector, error) {
				calls++
				v := []voiceVector{{1}, {0, 1}, {1}, {0, 1}, {1}, {0, 1}}
				if mode == "standard" || mode == "silent" {
					if len(audio) != 6 {
						t.Fatal("unexpected probe", len(audio))
					}
					return v, nil
				}
				if mode == "overlap" {
					v = append(v, voiceVector{0, 0, 0, 1})
				}
				if len(audio) != len(v)+1 {
					t.Fatal(len(audio), len(v))
				}
				if mode == "partial" {
					return v, nil
				}
				if mode == "singleton" {
					return append(v, voiceVector{.55, 0, .835}), nil
				}
				if len(audio[len(audio)-1]) != voiceMinimum {
					t.Fatal("padding")
				}
				if mode == "revoke" {
					revoke()
				}
				if mode == "distractor" {
					return append(v, voiceVector{.72, .69}), nil
				}
				return append(v, voiceVector{1}), nil
			}}
			run := m.matchIndependent
			if mode == "standard" {
				run = m.match
			}
			labels, err := run(t.Context(), rows, pcm)
			if calls != 1 || !slices.Equal(rows, before) {
				t.Fatal(calls, rows)
			}
			if mode == "partial" || mode == "revoke" {
				if len(labels) != 0 || mode == "partial" && err == nil {
					t.Fatal("partial result applied", labels, err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			got := labels[len(rows)-1]
			good := mode == "short" || mode == "singleton" || mode == "overlap"
			if (got == "s1") != good {
				t.Fatal(mode, labels)
			}
		})
	}
}

func TestVoiceReturnConflict(t *testing.T) {
	for _, mode := range []string{"existing", "competing", "simultaneous", "separate", "single window", "anchored elsewhere"} {
		t.Run(mode, func(t *testing.T) {
			var anchors, queries []voiceGroup
			var rows []Segment
			labels := map[int]string{0: "s1", 1: "s2", 2: "s1", 3: "s2"}
			for i := range 6 {
				id := fmt.Sprintf("s%d", i+1)
				a := voiceTurn(i/2, id, i*2, i*2+1)
				if i == 5 && mode != "competing" {
					a.mtdChunk = 3
				}
				if i == 5 && mode == "simultaneous" {
					a.Start = 8 * time.Second
				}
				if i == 4 && mode == "existing" {
					a.Start = 4 * time.Second
				}
				if mode == "single window" && i == 2 {
					a.mtdChunk = 0
				}
				rows = append(rows, a)
				g := voiceGroup{chunk: a.mtdChunk, rows: []int{i}, id: id}
				if i < 4 {
					anchors = append(anchors, g)
				} else {
					queries = append(queries, g)
				}
			}
			if mode == "anchored elsewhere" {
				// Neither of the two repeated IDs yielded audio here.
				rows = append(rows, voiceTurn(4, "s5", 12, 13), voiceTurn(4, "s6", 12, 13))
			}
			reconnectVoices(rows, labels, anchors, queries, []voiceVector{{1}, {0, 1}, {1}, {0, 1}, {1}, {1}})
			if (labels[4] == "s1") != (mode == "separate") || (labels[5] == "s1") != (mode == "separate" || mode == "existing") {
				t.Fatal(labels)
			}
		})
	}
}

func TestVoiceNinetyMinutes(t *testing.T) {
	// Ninety minutes of simultaneous and alternating turns. The encoder is
	// a deterministic test double so this measures scheduling, not DER.
	var rows []Segment
	for c := range 45 {
		for i := range 4 {
			a := c*120 + i*24
			row := voiceTurn(c, fmt.Sprintf("s%d", 4*c+i+1), a, a+27)
			row.mtdAudio = mtdWindow{time.Duration(c) * 120 * time.Second, time.Duration(c+1) * 120 * time.Second}
			rows = append(rows, row)
		}
	}
	pcm := make([]byte, 5400*asr.BytesPerSecond)
	calls := 0
	m := VoiceModel{consent: t.Context(), encode: func(ctx context.Context, audio [][]byte) ([]voiceVector, error) {
		calls++
		deadline, ok := ctx.Deadline()
		if !ok || time.Until(deadline) > 90*time.Second || len(audio) != 180 {
			t.Fatal("budget", len(audio))
		}
		v := make([]voiceVector, len(audio))
		for i, s := range audio {
			if len(s) != 6*asr.BytesPerSecond {
				t.Fatal("crop")
			}
			v[i][i%4] = 1
		}
		return v, nil
	}}
	labels, err := m.matchIndependent(t.Context(), rows, pcm)
	if err != nil || len(labels) != 180 || calls != 1 {
		t.Fatal(err, calls, len(labels))
	}
	for i := range rows {
		if labels[i] != fmt.Sprintf("s%d", i%4+1) {
			t.Fatal(i, labels[i])
		}
	}
}

func TestVoiceReturnCaps(t *testing.T) {
	one := speechPCM(time.Second, asr.SampleRate)
	var groups []voiceGroup
	var rows []Segment
	for i := range 18 {
		r := voiceTurn(i, fmt.Sprintf("s%d", i+1), 2*i, 2*i+1)
		r.mtdAudio = mtdWindow{r.Start, r.End + time.Second}
		rows = append(rows, r)
		groups = append(groups, voiceGroup{chunk: i, id: r.Speaker, rows: []int{i}, pcm: one})
	}
	// Budget uses six actual seconds per clip even if the source has twelve.
	clip := make([]byte, voiceLimit)
	for _, tc := range []struct{ base, want int }{{5, 0}, {6, 1}, {10, 1}, {64, 12}, {511, 1}, {512, 0}} {
		input := make([][]byte, tc.base)
		for i := range input {
			input[i] = clip
		}
		q, audio := returnQueries(groups, rows, input, 6*asr.BytesPerSecond)
		if len(q) != tc.want || len(audio) != tc.base+tc.want {
			t.Fatal(tc, len(q), len(audio))
		}
	}
}
