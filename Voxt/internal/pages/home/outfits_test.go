package home

import (
	"testing"
	"time"
)

func TestOutfitOn(t *testing.T) {
	for _, tc := range []struct {
		day, want string
	}{
		{"2026-11-21", ""},
		{"2026-12-14", ""},
		{"2026-12-15", OutfitChristmas},
		{"2026-12-25", OutfitChristmas},
		{"2026-12-26", OutfitChristmas},
		{"2026-12-27", ""},
		{"2026-12-31", OutfitNewYear},
		{"2027-01-02", OutfitNewYear},
		{"2027-01-03", ""},
		{"2027-02-04", ""},
		{"2027-02-05", OutfitSpring}, // the eve
		{"2027-02-12", OutfitSpring},
		{"2027-02-13", ""},
		{"2028-01-25", OutfitSpring},
	} {
		day, err := time.ParseInLocation("2006-01-02 15:04", tc.day+" 23:30", time.Local)
		if err != nil {
			t.Fatal(err)
		}
		if got := OutfitOn(day); got != tc.want {
			t.Errorf("%s: %q, want %q", tc.day, got, tc.want)
		}
	}
}
