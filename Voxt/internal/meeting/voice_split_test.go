package meeting

import (
	"fmt"
	"slices"
	"testing"
	"time"
)

func TestVoiceSplitSafety(t *testing.T) {
	for _, mode := range []string{"supported", "one boundary", "overlap", "rival", "weak", "minority", "nonfinal", "frozen", "different windows"} {
		t.Run(mode, func(t *testing.T) {
			var rows []Segment
			var groups []voiceGroup
			var vectors []voiceVector
			labels := map[int]string{}
			add := func(chunk int, id string, start int, v voiceVector) {
				i := len(rows)
				r := voiceTurn(chunk, fmt.Sprintf("s%d", i+1), start, start+3)
				rows = append(rows, r)
				groups = append(groups, voiceGroup{chunk: chunk, id: r.Speaker, rows: []int{i}})
				labels[i] = id
				vectors = append(vectors, v)
			}
			a, b := voiceVector{1}, voiceVector{.96, .28}
			if mode == "weak" {
				b = voiceVector{.6, .8}
			}
			for c := range 2 {
				add(c, "s1", c*10, a)
				add(c, "s2", c*10+3, b)
			}
			for c := 2; c < 6; c++ {
				add(c, "s1", c*10, a)
			}
			for c := 6; c < 9; c++ {
				add(c, "s2", c*10, b)
			}
			switch mode {
			case "one boundary":
				rows[1].Start += time.Millisecond
			case "overlap":
				rows[9].Start = rows[7].End - time.Millisecond
			case "rival":
				add(9, "s99", 90, a)
			case "minority":
				vectors[10] = voiceVector{.5, .866}
			case "nonfinal":
				rows[1].Final = false
			case "frozen":
				rows[8].Speaker = rows[1].Speaker
			case "different windows":
				rows[1].mtdChunk = 10
			}
			before := slices.Clone(rows)
			repairVoiceSplits(rows, labels, groups, vectors)
			if !slices.Equal(before, rows) {
				t.Fatal("rewrote transcript")
			}
			for i, r := range rows {
				want := "s1"
				if i == 1 || i == 3 || i >= 8 {
					want = "s2"
				}
				if i >= 8 && (mode == "supported" || mode == "frozen" && i > 8) {
					want = "s1"
				}
				if i == 11 {
					want = "s99"
				}
				if labels[i] != want {
					t.Fatal(mode, i, r.Speaker, labels)
				}
			}
		})
	}
}
