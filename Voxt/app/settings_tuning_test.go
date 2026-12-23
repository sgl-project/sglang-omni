package main

import (
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"strings"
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
	tu.Meeting.SummaryWindowWords = 50000
	g = groups(tu)
	if b := g[0].Picture[0]; len(b.Blocks) != 1 || !b.Blocks[0].Dark || b.Mark != 0 {
		t.Errorf("a recording under the threshold is not one piece after you stop: %+v", b)
	}
	if b := g[1].Picture[0]; b.Note != "1000 words: 10 parts, 4 at a time. Rounds: 3." || b.Lanes != 4 {
		t.Errorf("parts %+v", b)
	}
	// The correction's parts are the dictation's (g[1]); the meetings show the summary.
	if s := g[2].Picture; len(s) != 1 || s[0].Note != "The summary is written in one request." {
		t.Errorf("meeting picture %+v", s)
	}
}

// tuningEffectTests names, for each tuning row, the tests that set it and
// show the change against Voxt's own value: on and off for a switch.
var tuningEffectTests = map[string][]string{
	"asr.after":              {"TestPieceTuningTakesEffect"},
	"asr.min":                {"TestPieceTuningTakesEffect"},
	"asr.max":                {"TestPieceTuningTakesEffect"},
	"asr.pause":              {"TestPieceTuningTakesEffect"},
	"asr.earlyAfter":         {"TestEarlyPieceTuningTakesEffect"},
	"asr.earlyMin":           {"TestEarlyPieceTuningTakesEffect"},
	"asr.earlyMax":           {"TestEarlyPieceTuningTakesEffect"},
	"clean.partWords":        {"TestPartWordsTuned", "TestCorrectionPartsLikeDictation"},
	"clean.together":         {"TestPartsTogetherTuned", "TestLongDictationTogetherLimit", "TestCorrectionBatchesTogether", "TestSummaryWindowsTogether"},
	"clean.earlyAfter":       {"TestEarlyCleanAfterTuned", "TestEarlyCleanCatchesUpAt45Seconds"},
	"clean.separate":         {"TestSeparateParts", "TestEarlyCleanCatchesUpAt45Seconds"},
	"clean.carry":            {"TestCarrySentence", "TestCarrySentenceOff"},
	"clean.block":            {"TestLiveBlockCharsTuned", "TestLivePolishBlocks"},
	"clean.context":          {"TestLiveContextCharsTuned", "TestLivePolishBoundsTheContext"},
	"clean.headPause":        {"TestHeadPauseTuned"},
	"clean.headAsks":         {"TestHeadAsksTuned", "TestHeadStartAsks"},
	"clean.headKeep":         {"TestHeadKeepTuned", "TestHeadStartKeeps"},
	"clean.terms":            {"TestLiveMaxTermsTuned"},
	"clean.local":            {"TestLiveOnLocalLLMTuned", "TestLivePolishOff"},
	"meeting.thinking":       {"TestCorrectionTuning", "TestCorrectionUntuned"},
	"meeting.window":         {"TestSummaryWindowTuned"},
	"meeting.local":          {"TestOverlapOnLocalLLM", "TestCorrectionUntuned"},
	"meeting.summaryChars":   {"TestSummaryCharsTuned"},
	"meeting.summaryWindows": {"TestSummaryInWindowsTuned"},
	"meeting.summaryLive":    {"TestSummaryWhileRecording"},
	"meeting.summaryLiveMin": {"TestSummaryLiveMinutesTuned"},
	"meeting.afterStop":      {"TestLivePiecesLeaveTheRestToTheFinalPass", "TestLivePiecesOff", "TestFeedCorrection"},
}

// TestEveryTuningRowTested: a new tuning row needs a test that shows it
// takes effect, named in tuningEffectTests, and the tests named exist.
func TestEveryTuningRowTested(t *testing.T) {
	defined := map[string]bool{}
	decl := regexp.MustCompile(`(?m)^func (Test\w+)\(`)
	err := filepath.WalkDir(".", func(path string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() || !strings.HasSuffix(path, "_test.go") {
			return err
		}
		b, err := os.ReadFile(path)
		for _, m := range decl.FindAllSubmatch(b, -1) {
			defined[string(m[1])] = true
		}
		return err
	})
	if err != nil {
		t.Fatal(err)
	}
	for _, g := range tuningGroups(i18n.CurrentTranslator()) {
		for _, f := range g.fields {
			names, ok := tuningEffectTests[f.key]
			if !ok {
				t.Errorf("row %s: no test shows that it takes effect (tuningEffectTests)", f.key)
			}
			for _, n := range names {
				if !defined[n] {
					t.Errorf("row %s: no test %s", f.key, n)
				}
			}
		}
	}
}

// TestTuningTextInTips: the tuning rows show their title, control and
// default; what a row is and does is in its ⓘ, not on the page.
func TestTuningTextInTips(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.navigate("/settings/experimental")
	scrollToText(tt, "Part size for a long text")
	const effect = "Fewer seams between parts; each part takes longer on a slow model."
	if !has(tt, "Part size for a long text") || hasExact(tt, effect) || hasExact(tt, "Affects writing the answer (decode)") {
		t.Errorf("the page shows a row's effects: %q", firstTexts(tt))
	}
	var row tuningRowViewState
	for _, g := range buildTuningViewState(i18n.CurrentTranslator(), settings.Tuning{}) {
		for _, r := range g.Rows {
			if r.Key == "clean.partWords" {
				row = r
			}
		}
	}
	tip := tuningTip(row)
	for _, want := range []string{row.Help, "Higher: " + effect, "Lower: ", "Affects writing the answer (decode)"} {
		if !strings.Contains(tip, want) {
			t.Errorf("the tip %q has no %q", tip, want)
		}
	}
}

// TestUnitsLineUp: units of different widths start at the same x, so the
// number fields before them line up.
func TestUnitsLineUp(t *testing.T) {
	for path, units := range map[string][]string{
		"/settings/experimental": {"s", "ms", "words"},
		"/settings/audio":        {"MB", "min"},
	} {
		a, _, tt := newTestApp(t)
		a.navigate(path)
		frames(tt)
		first, ok := tt.Find(units[0])
		if !ok {
			t.Fatalf("%s: no unit %s: %q", path, units[0], firstTexts(tt))
		}
		for _, unit := range units[1:] {
			if got, ok := tt.Find(unit); !ok || got.X != first.X {
				t.Errorf("%s: unit %s at %v (found %v), %s at %v", path, unit, got.X, ok, units[0], first.X)
			}
		}
	}
}
