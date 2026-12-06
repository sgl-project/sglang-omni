package main

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// TestTuningRows: a row's default or a value out of its range stores
// zero (Voxt's own value); another value is stored and shows as changed;
// a switch and a choice store what was picked, the first choice zero.
func TestTuningRows(t *testing.T) {
	var tu settings.Tuning
	setTuningField(&tu, "clean.partWords", float64(compose.PieceWords), false, "")
	setTuningField(&tu, "asr.after", 30, false, "")
	setTuningField(&tu, "clean.together", 999, false, "")
	setTuningField(&tu, "clean.separate", 0, true, "")
	setTuningField(&tu, "meeting.thinking", 0, false, "High")
	if tu.Clean.PartWords != 0 || tu.ASR.PiecesAfterSec != 30 || tu.Clean.PartsTogether != 0 || !tu.Clean.SeparateParts || tu.Meeting.CorrectThinking != "high" {
		t.Fatalf("stored %+v", tu)
	}
	rows := map[string]tuningRowViewState{}
	for _, g := range buildTuningViewState(i18n.CurrentTranslator(), tu) {
		for _, r := range g.Rows {
			rows[r.Key] = r
		}
	}
	if r := rows["asr.after"]; !r.Changed || r.Value != 30 || r.Default != "Default: 60 s" {
		t.Errorf("asr.after %+v", r)
	}
	if r := rows["clean.partWords"]; r.Changed || r.Value != float64(compose.PieceWords) {
		t.Errorf("clean.partWords %+v", r)
	}
	if r := rows["meeting.thinking"]; !r.Changed || r.Choice != "High" {
		t.Errorf("meeting.thinking %+v", r)
	}
	setTuningField(&tu, "meeting.thinking", 0, false, "Low")
	if tu.Meeting.CorrectThinking != "" {
		t.Errorf("Low stored %q", tu.Meeting.CorrectThinking)
	}
}

// TestTuningPictures: each group's picture follows the rows' values, and
// every row says what raising and lowering it (a switch: on, off) does.
func TestTuningPictures(t *testing.T) {
	groups := func(tu settings.Tuning) []tuningGroupViewState {
		return buildTuningViewState(i18n.CurrentTranslator(), tu)
	}
	g := groups(settings.Tuning{})
	if got := g[0].Picture[0].Note; got != "A 3-minute recording: 5 pieces while you speak, 18 s left after you stop." {
		t.Errorf("default pieces: %q", got)
	}
	for _, group := range g {
		for _, r := range group.Rows {
			if len(r.Effects) != 2 || r.Effects[0].Text == "" || r.Effects[1].Text == "" {
				t.Errorf("%s effects %+v", r.Key, r.Effects)
			}
		}
	}
	if r := g[0].Rows[0]; r.Stage != "" {
		t.Errorf("a speech row names language model work: %q", r.Stage)
	}
	if r := g[1].Rows[3]; r.Key != "clean.separate" || r.Effects[0].Label != "Turned on" || r.Stage != "Affects reading the input (prefill)" {
		t.Errorf("a switch's effects %+v", r)
	}
	var tu settings.Tuning
	tu.ASR.PiecesAfterSec = 600
	tu.Clean.PartWords, tu.Clean.PartsTogether = 100, 4
	tu.Meeting.CorrectBatchLines, tu.Meeting.CorrectTurns, tu.Meeting.SummaryWindowRunes = 100, true, 100000
	g = groups(tu)
	if b := g[0].Picture[0]; len(b.Blocks) != 1 || !b.Blocks[0].Dark || b.Mark != 0 {
		t.Errorf("a recording under the threshold is not one piece after you stop: %+v", b)
	}
	if b := g[1].Picture[0]; b.Note != "1000 words: 10 parts, 4 at a time. Rounds: 3." || b.Lanes != 4 {
		t.Errorf("parts %+v", b)
	}
	correct := g[2].Picture[0]
	var heights []float64
	for _, b := range correct.Blocks {
		heights = append(heights, b.Height)
	}
	if len(heights) != 10 || heights[0] >= heights[1] || heights[2] != 1 || heights[9] != 1 {
		t.Errorf("correction requests' reading %v", heights)
	}
	if s := g[2].Picture[1]; s.Note != "The summary is written in one request." {
		t.Errorf("summary %q", s.Note)
	}
}
