package meeting

import (
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

func TestShortVoiceSafety(t *testing.T) {
	probe := voiceVector{1}
	for _, mode := range []string{"pass", "duplicate", "competitor", "ambiguous", "one speaker", "missing ID", "second weak", "different leading chunk"} {
		t.Run(mode, func(t *testing.T) {
			g := []voiceGroup{{chunk: 0, rows: []int{0}}, {chunk: 1, rows: []int{1}}, {chunk: 2, rows: []int{2}}}
			v := []voiceVector{{.8, .6}, {.6, .8}, {0, 0, 1}}
			l := map[int]string{0: "s1", 1: "s1", 2: "s2"}
			want := ""
			switch mode {
			case "pass":
				want = "s1"
			case "duplicate":
				g[0].chunk = 1
			case "competitor":
				v[2] = voiceVector{.605, 0, .796}
			case "ambiguous":
				v[0] = voiceVector{.61, .792}
				v[2] = voiceVector{.57, 0, .822}
			case "one speaker":
				l[2] = "s1"
			case "missing ID":
				delete(l, 0)
			case "second weak":
				v[1] = voiceVector{.42, .907}
			case "different leading chunk":
				g = append(g, voiceGroup{chunk: 1, rows: []int{3}})
				v = append(v, voiceVector{.9, .4358899})
				l[3] = "s1"
				want = "s1"
			}
			if got := shortVoiceChoice(probe, l, g, v); got != want {
				t.Fatalf("choice=%s want=%s", got, want)
			}
		})
	}
	if shortVoiceAudio(silencePCM(time.Second, asr.SampleRate)) != nil || shortVoiceAudio(speechPCM(799*time.Millisecond, asr.SampleRate)) != nil || shortVoiceAudio(speechPCM(2*time.Second, asr.SampleRate)) != nil {
		t.Fatal("invalid duration or silence")
	}
}

func TestShortVoiceOverlap(t *testing.T) {
	pcm := speechPCM(8*time.Second, asr.SampleRate)
	row := voiceTurn(0, "", 2, 3)
	if out := shortVoiceProbes([]Segment{row}, pcm, 1); len(out) != 1 || out[0].row != 0 || len(out[0].pcm) != voiceMinimum || out[0].clean != asr.BytesPerSecond {
		t.Fatalf("bad valid query count=%d", len(out))
	}
	for _, mode := range []string{"known", "unfinished", "empty", "whole", "nested", "overlap", "duplicate", "mic", "no capacity", "no recording"} {
		t.Run(mode, func(t *testing.T) {
			rows := []Segment{row}
			budget := 1
			input := pcm
			switch mode {
			case "known":
				rows[0].Speaker = "s1"
			case "unfinished":
				rows[0].Final = false
			case "empty":
				rows[0].Text = "  "
			case "whole":
				rows[0].mtdAudio = mtdWindow{row.Start, row.End}
			case "nested":
				rows = append(rows, voiceTurn(1, "s1", 0, 6), voiceTurn(2, "s2", 1, 2))
			case "overlap":
				next := voiceTurn(1, "s2", 2, 4)
				next.Start += 500 * time.Millisecond
				rows = append(rows, next)
			case "duplicate":
				rows = append(rows, row)
			case "mic":
				rows = append(rows, Segment{Source: SourceMic, Start: time.Second, End: 2500 * time.Millisecond})
			case "no capacity":
				budget = 0
			case "no recording":
				input = pcm[:asr.BytesPerSecond]
			}
			if out := shortVoiceProbes(rows, input, budget); len(out) != 0 {
				t.Fatal("unsafe probe")
			}
		})
	}
}

func TestShortVoiceAnchorBudget(t *testing.T) {
	var groups []voiceGroup
	raw := speechPCM(7*time.Second, asr.SampleRate)
	for i := range 10 {
		groups = append(groups, voiceGroup{chunk: i, id: "s1", pcm: raw})
	}
	groups = append(groups, voiceGroup{chunk: 10, id: "s8", pcm: raw[:voiceMinimum]})
	out := shortVoiceAnchors(groups)
	if len(out) != 5 || out[4].id != "s8" || len(out[4].pcm) != voiceMinimum {
		t.Fatalf("lost rival or wrong budget %d", len(out))
	}
	for i, g := range out[:4] {
		if g.chunk != i*3 || len(g.pcm) != 4*asr.BytesPerSecond || len(groups[g.chunk].pcm) != len(raw) {
			t.Fatal(i, g.chunk, len(g.pcm))
		}
	}
}

func TestShortVoiceAgreement(t *testing.T) {
	anchors := []voiceGroup{{chunk: 0, rows: []int{0}}, {chunk: 1, rows: []int{1}}, {chunk: 2, rows: []int{2}}}
	labels := map[int]string{0: "s1", 1: "s1", 2: "s2"}
	vectors := []voiceVector{{1}, {1}, {0, 1}}
	q := voiceVector{.5, 0, .8660254}
	if shortVoiceChoice(q, labels, anchors, vectors) != "" {
		t.Fatal("one view is insufficient")
	}
	if shortVoiceAgreement(q, voiceVector{.55, 0, .83516465}, labels, anchors, vectors) != "s1" {
		t.Fatal("clear agreement missed")
	}
	for _, loop := range []voiceVector{{.5, 0, -.8660254}, {0, .5, .8660254}, {.5, .4, .76811457}} {
		if shortVoiceAgreement(q, loop, labels, anchors, vectors) != "" {
			t.Fatal("conflicting or ambiguous view")
		}
	}
}
