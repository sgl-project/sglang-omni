package settings

import (
	"context"
	"testing"
)

func TestFontNormalizationAndResolution(t *testing.T) {
	cases := []struct {
		in      string
		want    string
		resolve string
	}{
		{"", FontDefault, ""},
		{"  ", FontDefault, ""},
		{"default", FontDefault, ""},
		{"Sans", FontDefault, ""},
		{"serif", FontSerif, "Charter, Songti SC"},
		{"  SERIF \n", FontSerif, "Charter, Songti SC"},
		{"mono", FontMono, "monospace"},
		{"Mono", FontMono, "monospace"},
		{"Times New Roman", FontDefault, ""},
		{"LXGW WenKai, Georgia", FontDefault, ""},
	}
	for _, tc := range cases {
		if got := NormalizeFont(tc.in); got != tc.want {
			t.Errorf("NormalizeFont(%q) = %q, want %q", tc.in, got, tc.want)
		}
		if got := ResolveFont(tc.in); got != tc.resolve {
			t.Errorf("ResolveFont(%q) = %q, want %q", tc.in, got, tc.resolve)
		}
	}

	// Presets survive store persistence and unknown values normalize back to default.
	ctx := context.Background()
	docs := &memDocs{}
	store, err := Open(ctx, docs, nil)
	if err != nil {
		t.Fatal(err)
	}
	if err := store.Update(ctx, func(s *Settings) {
		s.Appearance.Font = "  SERIF \n"
	}); err != nil {
		t.Fatal(err)
	}
	reopened, err := Open(ctx, docs, nil)
	if err != nil {
		t.Fatal(err)
	}
	if got := reopened.Get().Appearance.Font; got != FontSerif {
		t.Fatalf("reopened Appearance.Font = %q, want %q", got, FontSerif)
	}
	if err := reopened.Update(ctx, func(s *Settings) {
		s.Appearance.Font = "Unknown Font"
	}); err != nil {
		t.Fatal(err)
	}
	if got := reopened.Get().Appearance.Font; got != FontDefault {
		t.Fatalf("unknown Appearance.Font = %q, want %q", got, FontDefault)
	}
}
