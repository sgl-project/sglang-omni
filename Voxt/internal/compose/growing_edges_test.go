package compose

import (
	"fmt"
	"reflect"
	"slices"
	"strings"
	"testing"
)

// edgeText is sentences of these word counts, every word unique, in English ("s3w1 … s3w9.") or Chinese
// (characters of one sentence, then "。", each a word), so a dropped or doubled word shows.
func edgeText(zh bool, sizes ...int) string {
	var b strings.Builder
	for i, n := range sizes {
		if zh {
			for j := range n - 1 {
				b.WriteRune(rune(0x4e00 + (i*97+j)%20000))
			}
			b.WriteString("。")
			continue
		}
		if i > 0 {
			b.WriteString(" ")
		}
		for j := range n {
			if j > 0 {
				b.WriteString(" ")
			}
			fmt.Fprintf(&b, "s%dw%d", i, j)
		}
		b.WriteString(".")
	}
	return b.String()
}

func growingPieces(t *testing.T, text string) []Piece {
	t.Helper()
	ps, err := GrowingParts(Input{Task: Transcribe, Cleanup: true, MainLanguage: "zh", Text: text})
	if err != nil {
		t.Fatal(err)
	}
	out := make([]Piece, len(ps))
	for i, p := range ps {
		out[i] = p.Piece
	}
	return out
}

// Up to 300 words a transcript is one part, the same request BuildParts makes; at 301 it is two. The parts give
// the text back, no word dropped or doubled.
func TestGrowingPartsAt300Words(t *testing.T) {
	for _, zh := range []bool{false, true} {
		for _, c := range []struct {
			sizes []int
			parts int
		}{
			{[]int{100, 100, 99}, 1}, {[]int{100, 100, 100}, 1}, {[]int{100, 100, 101}, 2},
			{[]int{150, 149}, 1}, {[]int{150, 150}, 1}, {[]int{150, 151}, 2}, {[]int{299}, 1}, {[]int{300}, 1},
		} {
			text := edgeText(zh, c.sizes...)
			in := Input{Task: Transcribe, Cleanup: true, MainLanguage: "zh", Text: text}
			grown, err := GrowingParts(in)
			if err != nil {
				t.Fatal(err)
			}
			if len(grown) != c.parts || joinPieces(growingPieces(t, text)) != text {
				t.Errorf("zh=%v %v (%d words): %d parts, want %d, or the text is not given back", zh, c.sizes, words(text), len(grown), c.parts)
			}
			if c.parts == 1 {
				if balanced, _ := BuildParts(in); !reflect.DeepEqual(grown, balanced) {
					t.Errorf("zh=%v %v: under 300 words GrowingParts differs from BuildParts", zh, c.sizes)
				}
			}
		}
	}
}

// Over 300 words the first part ends at the first sentence end at or past 150 words: a sentence ending at word 149
// stays with the next one, one ending at 150 or 151 ends the part. Every prefix of the speech (word by word) settles
// the same parts as the final.
func TestGrowingPartsCutAt150Words(t *testing.T) {
	for _, zh := range []bool{false, true} {
		for _, c := range []struct{ first, want int }{{149, 159}, {150, 150}, {151, 151}} {
			sizes := append([]int{c.first - 10}, slices.Repeat([]int{10}, 20)...) // 340 words or so: two parts
			text := edgeText(zh, sizes...)
			final := growingPieces(t, text)
			if got := words(final[0].Text); got != c.want || joinPieces(final) != text {
				t.Errorf("zh=%v first sentence end at %d: first part %d words, want %d, or the text is not given back", zh, c.first, got, c.want)
			}
			var at []int // the end of each word (English) or character (Chinese)
			for i, r := range text {
				if zh || r == ' ' || r == '.' {
					at = append(at, i+len(string(r)))
				}
			}
			for _, n := range at {
				grown := growingPieces(t, text[:n])
				for i, p := range grown[:len(grown)-1] {
					if p != final[i] {
						t.Fatalf("zh=%v first end %d: at byte %d part %d of %d is not the final's", zh, c.first, n, i+1, len(grown))
					}
				}
			}
		}
	}
}

// A sentence said twice on both sides of a cut is kept twice, once in each part.
func TestGrowingPartsKeepRepeatAcrossCut(t *testing.T) {
	filler, repeat := "这周的进度整体正常，大家辛苦了。", "上线时间定在月底。"
	var b strings.Builder
	for words(b.String())+words(repeat) < 150 {
		b.WriteString(filler)
	}
	b.WriteString(repeat + repeat)
	for words(b.String()) < 330 {
		b.WriteString(filler)
	}
	ps := growingPieces(t, b.String())
	if len(ps) < 2 || strings.Count(ps[0].Text, repeat) != 1 || strings.Count(ps[1].Text, repeat) != 1 || joinPieces(ps) != b.String() {
		t.Errorf("repeat across the cut: %d parts, %d and %d copies", len(ps), strings.Count(ps[0].Text, repeat), strings.Count(ps[1].Text, repeat))
	}
}
