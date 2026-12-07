package settings

import (
	"context"
	"strings"
	"testing"
)

func TestFontNormalizationAndResolution(t *testing.T) {
	cases := []struct {
		in      string
		want    string
		resolve string
		custom  bool
	}{
		{"", "", "", false},
		{"  ", "", "", false},
		{"default", "", "", false},
		{"Sans", "", "", false},
		{"serif", FontSerif, "Charter, Songti SC", false},
		{"  SERIF \n", FontSerif, "Charter, Songti SC", false},
		{"mono", FontMono, "monospace", false},
		{"Mono", FontMono, "monospace", false},
		{"LXGW WenKai, Georgia", "LXGW WenKai, Georgia", "LXGW WenKai, Georgia", true},
		{" Times New Roman\r\n", "Times New Roman", "Times New Roman", true},
		{"Iowan Old Style,\x00 Songti SC", "Iowan Old Style, Songti SC", "Iowan Old Style, Songti SC", true},
	}
	for _, tc := range cases {
		if got := NormalizeFont(tc.in); got != tc.want {
			t.Errorf("NormalizeFont(%q) = %q, want %q", tc.in, got, tc.want)
		}
		if got := ResolveFont(tc.in); got != tc.resolve {
			t.Errorf("ResolveFont(%q) = %q, want %q", tc.in, got, tc.resolve)
		}
		if got := IsCustomFont(tc.in); got != tc.custom {
			t.Errorf("IsCustomFont(%q) = %v, want %v", tc.in, got, tc.custom)
		}
	}

	// Custom stacks are capped at MaxFontLength bytes without splitting UTF-8.
	long := strings.Repeat("宋", 100) // 300 bytes
	got := NormalizeFont(long)
	if len(got) > MaxFontLength {
		t.Fatalf("len(NormalizeFont(long)) = %d, want <= %d", len(got), MaxFontLength)
	}
	if !strings.HasPrefix(long, got) || len(got) == 0 {
		t.Fatalf("NormalizeFont truncated UTF-8 unexpectedly: %q", got)
	}

	// Custom font stacks survive store persistence and round-trip migration.
	ctx := context.Background()
	docs := &memDocs{}
	store, err := Open(ctx, docs, nil)
	if err != nil {
		t.Fatal(err)
	}
	if err := store.Update(ctx, func(s *Settings) {
		s.Appearance.Font = "  LXGW WenKai, Georgia\n"
	}); err != nil {
		t.Fatal(err)
	}
	reopened, err := Open(ctx, docs, nil)
	if err != nil {
		t.Fatal(err)
	}
	if got := reopened.Get().Appearance.Font; got != "LXGW WenKai, Georgia" {
		t.Fatalf("reopened Appearance.Font = %q, want %q", got, "LXGW WenKai, Georgia")
	}
}
