package settings

import (
	"context"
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

func TestTranscribeSelectionAction(t *testing.T) {
	if got := Defaults().Features.Transcribe.SelectionAction; got != SelectionTranscribe {
		t.Fatalf("default SelectionAction = %q, want %q", got, SelectionTranscribe)
	}
	for _, tc := range []struct{ in, want string }{
		{"", SelectionTranscribe},
		{"transcribe", SelectionTranscribe},
		{" TRANSCRIBE ", SelectionTranscribe},
		{"rewrite", SelectionRewrite},
		{" Rewrite ", SelectionRewrite},
		{"dictionary", SelectionDictionary},
		{" DICTIONARY ", SelectionDictionary},
		{"unknown", SelectionTranscribe},
	} {
		if got := NormalizeSelectionAction(tc.in); got != tc.want {
			t.Errorf("NormalizeSelectionAction(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
	for _, action := range []string{SelectionTranscribe, SelectionRewrite, SelectionDictionary} {
		s := Defaults()
		s.Features.Transcribe.SelectionAction = action
		data, err := json.Marshal(s)
		if err != nil {
			t.Fatal(err)
		}
		back, err := Migrate(data)
		if err != nil || back.Features.Transcribe.SelectionAction != action {
			t.Errorf("%q round-trip: %q (%v)", action, back.Features.Transcribe.SelectionAction, err)
		}
	}
	for doc, want := range map[string]string{
		`{"version":6}`: SelectionTranscribe,
		`{"version":8,"features":{"transcribe":{"enhance":true}}}`:                  SelectionTranscribe,
		`{"version":8,"features":{"transcribe":{"selectionAction":"transcribe"}}}`:  SelectionTranscribe,
		`{"version":8,"features":{"transcribe":{"selectionAction":"rewrite"}}}`:     SelectionRewrite,
		`{"version":8,"features":{"transcribe":{"selectionAction":"dictionary"}}}`:  SelectionDictionary,
		`{"version":8,"features":{"transcribe":{"selectionAction":"bogus-value"}}}`: SelectionTranscribe,
	} {
		s, err := Migrate([]byte(doc))
		if err != nil || s.Features.Transcribe.SelectionAction != want {
			t.Errorf("%s: got %q, want %q (%v)", doc, s.Features.Transcribe.SelectionAction, want, err)
		}
	}
	store := NewMemory()
	if err := store.Update(context.Background(), func(s *Settings) {
		s.Features.Transcribe.SelectionAction = " REWRITE "
	}); err != nil {
		t.Fatal(err)
	}
	if got := store.Get().Features.Transcribe.SelectionAction; got != SelectionRewrite {
		t.Fatalf("Store.Update normalized to %q, want %q", got, SelectionRewrite)
	}
	if err := store.Update(context.Background(), func(s *Settings) {
		s.Features.Transcribe.SelectionAction = "invalid"
	}); err != nil {
		t.Fatal(err)
	}
	if got := store.Get().Features.Transcribe.SelectionAction; got != SelectionTranscribe {
		t.Fatalf("Store.Update invalid normalized to %q, want %q", got, SelectionTranscribe)
	}
}
