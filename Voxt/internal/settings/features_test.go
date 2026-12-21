package settings

import (
	"encoding/json"
	"testing"
)

// TestCardSizeClamp: a saved card size keeps its meaning with the fill
// size added: 0 to 3 read back as stored, anything outside clamps.
func TestCardSizeClamp(t *testing.T) {
	f := Features{CardSizes: map[string]int{"rewrite": 3, "translate": 9, "transcribe": -1}}
	if got := f.CardSize("rewrite"); got != 3 {
		t.Errorf("the fill size reads as %d, want 3", got)
	}
	if got := f.CardSize("translate"); got != CardSizeSteps-1 {
		t.Errorf("a size past the last reads as %d, want %d", got, CardSizeSteps-1)
	}
	if got := f.CardSize("transcribe"); got != 0 {
		t.Errorf("a negative size reads as %d, want 0", got)
	}
}

// TestStoredCardSizesKeepTheirMeaning: settings written before Fill keep
// the same small, medium and large widths.
func TestStoredCardSizesKeepTheirMeaning(t *testing.T) {
	var features Features
	if err := json.Unmarshal([]byte(`{"cardSizes":{"rewrite":0,"translate":1,"transcribe":2}}`), &features); err != nil {
		t.Fatal(err)
	}
	for _, test := range []struct {
		kind string
		want int
	}{{"rewrite", 0}, {"translate", 1}, {"transcribe", 2}} {
		if got := features.CardSize(test.kind); got != test.want {
			t.Errorf("%s: size %d, want %d", test.kind, got, test.want)
		}
	}
}

// TestFormattingModes: punctuation and spacing choices round-trip cleanly,
// and empty or unknown values fall back to the safe defaults (keep, off).
func TestFormattingModes(t *testing.T) {
	for _, tc := range []struct {
		punc, space string
	}{
		{PunctuationKeep, SpacingOff},
		{PunctuationKeep, SpacingRemove},
		{PunctuationKeep, SpacingAdd},
		{PunctuationNoEnd, SpacingOff},
		{PunctuationNoEnd, SpacingRemove},
		{PunctuationNoEnd, SpacingAdd},
	} {
		s := Defaults()
		s.Features.Transcribe.SetPunctuationMode(tc.punc)
		s.Features.Transcribe.SetSpacingMode(tc.space)
		data, err := json.Marshal(s)
		if err != nil {
			t.Fatal(err)
		}
		m, err := Migrate(data)
		if err != nil {
			t.Fatal(err)
		}
		if got := m.Features.Transcribe.PunctuationMode(); got != tc.punc {
			t.Errorf("punctuation(%s): got %q", tc.punc, got)
		}
		if got := m.Features.Transcribe.SpacingMode(); got != tc.space {
			t.Errorf("spacing(%s): got %q", tc.space, got)
		}
	}
	for doc, want := range map[string][2]string{
		`{"version":3}`: {PunctuationKeep, SpacingOff},
		`{"version":3,"features":{"transcribe":{"punctuation":"unknown","spacing":"weird"}}}`: {PunctuationKeep, SpacingOff},
		`{"version":3,"features":{"transcribe":{"punctuation":"noEnd","spacing":"off"}}}`:     {PunctuationNoEnd, SpacingOff},
		`{"version":3,"features":{"transcribe":{"punctuation":"noEnd","spacing":"add"}}}`:     {PunctuationNoEnd, SpacingAdd},
		`{"version":3,"features":{"transcribe":{"punctuation":"noEnd","spacing":"remove"}}}`:  {PunctuationNoEnd, SpacingRemove},
	} {
		s, err := Migrate([]byte(doc))
		if err != nil {
			t.Fatalf("%s: %v", doc, err)
		}
		if got := [2]string{s.Features.Transcribe.PunctuationMode(), s.Features.Transcribe.SpacingMode()}; got != want {
			t.Errorf("%s: got %v, want %v", doc, got, want)
		}
	}
}

// TestCleanWhen: each clean-up choice survives a save and a load, and
// documents from before the choice keep their meaning: cleanAfterStop
// true is After Stop, false or absent the default (with the head start).
func TestCleanWhen(t *testing.T) {
	for _, when := range []string{CleanAhead, CleanTurns, CleanAtStop} {
		s := Defaults()
		s.Features.Transcribe.SetCleanWhen(when)
		data, err := json.Marshal(s)
		if err != nil {
			t.Fatal(err)
		}
		m, err := Migrate(data)
		if err != nil || m.Features.Transcribe.CleanWhen() != when {
			t.Errorf("%s: read back %q, %v", when, m.Features.Transcribe.CleanWhen(), err)
		}
	}
	for doc, want := range map[string]string{
		`{"version":3}`: CleanAhead,
		`{"version":3,"features":{"transcribe":{"enhance":true,"cleanup":true}}}`:                        CleanAhead,
		`{"version":3,"features":{"transcribe":{"enhance":true,"cleanup":true,"cleanAfterStop":false}}}`: CleanAhead,
		`{"version":3,"features":{"transcribe":{"enhance":true,"cleanup":true,"cleanAfterStop":true}}}`:  CleanAtStop,
	} {
		s, err := Migrate([]byte(doc))
		if err != nil || s.Features.Transcribe.CleanWhen() != want {
			t.Errorf("%s: %q, want %q (%v)", doc, s.Features.Transcribe.CleanWhen(), want, err)
		}
	}
}

func TestTaskApprovalDefaultAndOptOut(t *testing.T) {
	s, err := Migrate([]byte(`{"features":{"tasksOn":false}}`))
	if err != nil || !s.Features.TaskAsk || s.Features.TasksOn || s.Features.TaskTold {
		t.Fatalf("missing approval preference: %v, %v", s.Features, err)
	}
	s.Features.TaskAsk = false
	b, err := json.Marshal(s)
	if err != nil {
		t.Fatal(err)
	}
	got, err := Migrate(b)
	if err != nil || got.Features.TaskAsk {
		t.Fatalf("explicit opt-out lost: %v", err)
	}
}
