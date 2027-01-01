package compose

import (
	"strings"
	"testing"
	"unicode/utf8"
)

// A spoken correction right after a growing part's cut ("…三点。不对，改成四点。"), or one sentence later, must be
// cleaned in the part of what it corrects, or that part keeps the replaced value; and a part settled while the correction is still being
// spoken must not change once it is said (only text over 300 words has parts, so this needs a later cut).
func TestGrowingPartsKeepCorrectionWithWhatItCorrects(t *testing.T) {
	filler := "这周的进度整体正常，大家辛苦了。"
	target := "周四的评审会定在下午三点，地点在三楼的大会议室。"
	for _, c := range []struct {
		fix  string
		lead int // parts before the target's
	}{{"不对，改成下午四点。", 0}, {"前面说的评审会时间，改成下午四点。", 0}, {"不对，改成下午四点。", 1}, {"前面说的评审会时间，改成下午四点。", 1},
		{"大家记得提前准备材料。不对，改成下午四点。", 0}, {"大家记得提前准备材料。不对，改成下午四点。", 1}} {
		fix := c.fix
		var b strings.Builder
		for range c.lead { // a part of fillers: it ends at the first filler that reaches 150 words
			for n := words(b.String()); words(b.String())-n < 150; {
				b.WriteString(filler)
			}
		}
		for n := words(b.String()); words(b.String())-n+words(target) < 150; { // the target ends its part: the cut follows it
			b.WriteString(filler)
		}
		b.WriteString(target + fix)
		for words(b.String()) < 360 {
			b.WriteString(filler)
		}
		full := b.String()
		parts := func(text string) []string {
			ps, err := GrowingParts(Input{Task: Transcribe, Cleanup: true, MainLanguage: "zh", Text: text})
			if err != nil {
				t.Fatal(err)
			}
			var out []string
			for _, p := range ps {
				out = append(out, p.User)
			}
			return out
		}
		final := parts(full)
		if len(final) < c.lead+2 || !strings.Contains(final[c.lead], target+fix) {
			t.Fatalf("%q after %d parts: the correction is not in its target's part (%d parts)", fix, c.lead, len(final))
		}
		for n := 1; n < utf8.RuneCountInString(full); n++ {
			grown := parts(string([]rune(full)[:n]))
			for i, p := range grown[:len(grown)-1] {
				if p != final[i] {
					t.Fatalf("%q after %d parts: at %d characters part %d of %d is not the final's", fix, c.lead, n, i+1, len(grown))
				}
			}
		}
	}
}

// A correction that names what it corrects several sentences after a growing part's cut ("前面说的评审会时间，改成…")
// pulls the part holding the named value back open, so the early clean-up of that part, kept by its exact request,
// is not reused with the old value; the parts before it stay as settled, and so does everything when the name
// matches nothing said.
func TestGrowingPartsReopenThePartABackReferenceNames(t *testing.T) {
	filler := "这周的进度整体正常，大家辛苦了。"
	target := "周四的评审会定在下午三点，地点在三楼的大会议室。"
	between := "设计稿已经交给开发了。测试环境下周一准备好。"
	parts := func(text string) []string {
		ps, err := GrowingParts(Input{Task: Transcribe, Cleanup: true, MainLanguage: "zh", Text: text})
		if err != nil {
			t.Fatal(err)
		}
		var out []string
		for _, p := range ps {
			out = append(out, p.User)
		}
		return out
	}
	for _, c := range []struct {
		fix    string
		reopen bool
	}{{"前面说的评审会时间，改成下午四点。", true}, {"刚才提到的评审会，应该是下午四点。", true}, {"前面说的预算表，改成五万。", false}} {
		var b strings.Builder
		for words(b.String()) < 150 { // part 1: fillers only
			b.WriteString(filler)
		}
		for n := words(b.String()); words(b.String())-n+words(target) < 150; { // part 2 ends with the target
			b.WriteString(filler)
		}
		b.WriteString(target + between)
		before := b.String() // the correction is not said yet
		b.WriteString(c.fix)
		for words(b.String()) < 520 {
			b.WriteString(filler)
		}
		full := b.String()
		early, final := parts(before+"那个"), parts(full) // "那个": a sentence still being spoken
		if len(early) != 3 || !strings.Contains(early[1], target) || strings.Contains(early[1], between) {
			t.Fatalf("%q: the target does not end the second of 3 parts before the correction: %d parts", c.fix, len(early))
		}
		if early[0] != final[0] {
			t.Fatalf("%q: the part before the target's changed", c.fix)
		}
		if got := early[1] == final[1]; got == c.reopen {
			t.Fatalf("%q: the target's part reused = %v, want %v", c.fix, got, !c.reopen)
		}
		if c.reopen && !strings.Contains(final[1], target+between+c.fix) {
			t.Fatalf("%q: the correction is not cleaned with its target", c.fix)
		}
		from := utf8.RuneCountInString(before) + utf8.RuneCountInString(c.fix)
		for n := from; n < utf8.RuneCountInString(full); n++ { // once said, the reopened part settles again
			grown := parts(string([]rune(full)[:n]))
			for i, p := range grown[:len(grown)-1] {
				if p != final[i] {
					t.Fatalf("%q: at %d characters part %d of %d is not the final's", c.fix, n, i+1, len(grown))
				}
			}
		}
	}
}
