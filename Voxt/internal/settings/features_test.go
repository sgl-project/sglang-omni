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

func TestTaskPermissionMigration(t *testing.T) {
	for _, doc := range []string{`{}`, `{"features":{"taskAsk":false}}`, `{"features":{"taskAsk":true}}`, `{"features":{"taskPermission":"unknown"}}`} {
		s, err := Migrate([]byte(doc))
		if err != nil || s.Features.TaskPermission != TaskAutomatic || !s.Features.TasksOn || s.Features.TaskTold {
			t.Fatalf("%s: %+v %v", doc, s.Features, err)
		}
	}
	for _, mode := range []string{TaskAutomatic, TaskCritical, TaskAll} {
		s := Defaults()
		s.Features.TaskPermission = mode
		b, err := json.Marshal(s)
		if err != nil {
			t.Fatal(err)
		}
		got, err := Migrate(b)
		if err != nil || got.Features.TaskPermission != mode {
			t.Fatalf("%s: %v", mode, err)
		}
	}
}

func TestExplicitTaskOptOut(t *testing.T) {
	s := Defaults()
	s.Features.TasksOn = false
	b, err := json.Marshal(s)
	if err != nil {
		t.Fatal(err)
	}
	got, err := Migrate(b)
	if err != nil || got.Features.TasksOn {
		t.Fatalf("explicit opt-out lost: %v", err)
	}
}

// The switch for the Chrome extension became the choice of the browser for
// sites that need an account.
func TestTaskAccountMigration(t *testing.T) {
	for doc, want := range map[string]string{
		`{}`: "",
		`{"version":4,"features":{"taskExtension":false}}`:                       "",
		`{"version":4,"features":{"taskExtension":true}}`:                        TaskAccountChrome,
		`{"version":4,"features":{"taskExtension":true,"taskAccount":"voxt"}}`:   "voxt",
		`{"version":4,"features":{"taskExtension":true,"taskAccount":"chrome"}}`: TaskAccountChrome,
	} {
		s, err := Migrate([]byte(doc))
		if err != nil || s.Features.TaskAccount != want {
			t.Errorf("%s: %q %v", doc, s.Features.TaskAccount, err)
		}
	}
}
