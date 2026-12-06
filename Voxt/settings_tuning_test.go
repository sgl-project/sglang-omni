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
