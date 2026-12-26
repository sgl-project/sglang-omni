//go:build darwin

package lang

import "testing"

func TestMandarinPinyin(t *testing.T) {
	if got, want := MandarinPinyin("微信"), "wei xin"; got != want {
		t.Fatalf("MandarinPinyin(%q) = %q, want %q", "微信", got, want)
	}
	if got, want := MandarinPinyin("微新"), MandarinPinyin("微信"); got != want {
		t.Fatalf("homophones differ: MandarinPinyin(%q) = %q, MandarinPinyin(%q) = %q", "微新", got, "微信", want)
	}
}

func TestChineseWord(t *testing.T) {
	for _, tc := range []struct {
		text       string
		start, end int
		lo, hi     int
		ok         bool
	}{
		{"请打开微信", 4, 5, 3, 5, true},  // 信 -> 微信
		{"请打开微信", 2, 4, 0, 0, false}, // 开微 crosses word boundary
		// Non-BMP Han character shifts UTF-16 offsets by 2 while rune indices stay 1.
		{"请𠀀微信", 3, 4, 2, 4, true}, // 信 -> 微信
		{"请打开微信", -1, 1, 0, 0, false},
		{"请打开微信", 2, 2, 0, 0, false},
		{"请打开微信", 4, 6, 0, 0, false},
	} {
		lo, hi, ok := ChineseWord(tc.text, tc.start, tc.end)
		if lo != tc.lo || hi != tc.hi || ok != tc.ok {
			t.Errorf("ChineseWord(%q, %d, %d) = (%d, %d, %v), want (%d, %d, %v)",
				tc.text, tc.start, tc.end, lo, hi, ok, tc.lo, tc.hi, tc.ok)
		}
	}
}
