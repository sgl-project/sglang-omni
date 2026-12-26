package settings

import (
	"context"
	"testing"
)

func TestReadingFontDefaultsAndLegacyMigration(t *testing.T) {
	if got := Defaults().Appearance.Font; got != FontSerif {
		t.Fatalf("fresh install reading font = %q, want %q", got, FontSerif)
	}
	for _, tc := range []struct {
		name string
		doc  string
		want string
	}{
		{"old implicit default stays sans", `{"version":8,"appearance":{"theme":"system","scale":1}}`, FontDefault},
		{"old explicit sans stays sans", `{"version":8,"appearance":{"font":""}}`, FontDefault},
		{"old serif choice survives", `{"version":8,"appearance":{"font":"serif"}}`, FontSerif},
		{"current mono choice survives", `{"version":8,"appearance":{"font":"mono"}}`, FontMono},
		{"current sans choice survives", `{"version":8,"appearance":{"font":""}}`, FontDefault},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := Migrate([]byte(tc.doc))
			if err != nil {
				t.Fatal(err)
			}
			if got.Appearance.Font != tc.want {
				t.Fatalf("migrated font = %q, want %q", got.Appearance.Font, tc.want)
			}
		})
	}
}

func TestReadingFontChoicesSurviveReopening(t *testing.T) {
	ctx := context.Background()
	docs := &memDocs{}
	store, err := Open(ctx, docs, nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{FontDefault, FontSerif, FontMono} {
		if err := store.Update(ctx, func(s *Settings) { s.Appearance.Font = want }); err != nil {
			t.Fatal(err)
		}
		reopened, err := Open(ctx, docs, nil)
		if err != nil {
			t.Fatal(err)
		}
		if got := reopened.Get().Appearance.Font; got != want {
			t.Fatalf("reopened font = %q, want %q", got, want)
		}
		store = reopened
	}
}

func TestPureBlackThemeSurvivesReopening(t *testing.T) {
	ctx := context.Background()
	docs := &memDocs{}
	store, err := Open(ctx, docs, nil)
	if err != nil {
		t.Fatal(err)
	}
	if err := store.Update(ctx, func(s *Settings) { s.Appearance.Theme = ThemeBlack }); err != nil {
		t.Fatal(err)
	}
	reopened, err := Open(ctx, docs, nil)
	if err != nil {
		t.Fatal(err)
	}
	if got := reopened.Get().Appearance.Theme; got != ThemeBlack {
		t.Fatalf("reopened theme = %q, want %q", got, ThemeBlack)
	}
}
