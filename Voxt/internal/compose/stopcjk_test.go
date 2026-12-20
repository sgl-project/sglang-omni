package compose

import "testing"

// stop-cjk.patch: StopBeforeCJK is off by default; each test sets it and puts it back.
func withStopCJK(on bool, f func()) {
	StopBeforeCJK.Store(on)
	defer func() { StopBeforeCJK.Store(false) }()
	f()
}

const glued = "Thanks for the talk, I think it might not converge.嗯，我觉得这篇论文的核心在于那个 attention 的优化，然后准确率是百分之八十八。"

// Off, the English sentence stays glued to the Chinese one: one piece that opens in English.
func TestGluedStopIsOnePieceByDefault(t *testing.T) {
	if ps := LanguagePieces(glued); len(ps) != 1 {
		t.Fatalf("default: %d pieces, want 1 (the fault this switch addresses)", len(ps))
	}
}

// On, the English sentence and the Chinese run become their own pieces.
func TestStopBeforeCJKSplitsTheLanguages(t *testing.T) {
	withStopCJK(true, func() {
		ps := LanguagePieces(glued)
		if len(ps) != 2 || ps[0].Text != "Thanks for the talk, I think it might not converge." || ps[1].Text[:3] != "嗯" {
			t.Fatalf("on: %q", ps)
		}
		if ps[0].Text+ps[0].After+ps[1].Text != glued {
			t.Fatalf("on: pieces do not join back to the text: %q", ps)
		}
	})
}

// Full stops not followed by CJK cut as before: decimals, versions and abbreviations stay whole.
func TestStopBeforeCJKLeavesOtherStops(t *testing.T) {
	for _, s := range []string{"版本 2.5 已经发了，准确率 88.5%。", "Mr. Smith set it to 0.005. Then it ran.", "用 v1.2.3 跑。"} {
		var on, off []Piece
		withStopCJK(true, func() { on = units(s, 0) })
		off = units(s, 0)
		if len(on) != len(off) {
			t.Fatalf("%q: %d units on, %d off", s, len(on), len(off))
		}
	}
}
