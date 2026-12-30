package lang

import (
	"testing"
	"unicode"
)

// TestWordMark: "address" in eleven scripts with spaces between words is
// letters and word marks; in four without, a mark is none.
func TestWordMark(t *testing.T) {
	for _, tc := range []struct {
		words []string
		want  bool
	}{
		{[]string{"पता", "ঠিকানা", "ਪਤਾ", "સરનામું", "ଠିକଣା", "முகவரி", "చిరునామా", "ವಿಳಾಸ", "വിലാസം", "ලිපිනය", "އެޑްރެސް"}, true},
		{[]string{"ที่อยู่", "ທີ່ຢູ່", "អាសយដ្ឋាន", "လိပ်စာ"}, false},
	} {
		for _, word := range tc.words {
			marks := 0
			for _, r := range word {
				if unicode.IsLetter(r) != unicode.IsMark(r) && WordMark(r) != (unicode.IsMark(r) && tc.want) {
					t.Errorf("WordMark(%U) of %q = %v", r, word, WordMark(r))
				}
				if unicode.IsMark(r) {
					marks++
				}
			}
			if marks == 0 {
				t.Errorf("%q has no mark", word)
			}
		}
	}
}

// TestOptionalSign: the points of Arabic and Hebrew, accents, joiners, and
// the dots, nasal signs and visarga of Hindi and its sister languages; no
// vowel sign, tone mark or letter.
func TestOptionalSign(t *testing.T) {
	for _, r := range "\u064b\u0656\u05b8\u0301\u200c\u200d\u0901\u0902\u0903\u093c\u0981\u0a01\u0a02\u0a3c\u0a70\u0a81\u0a82\u0b01\u0e4c" {
		if !OptionalSign(r) {
			t.Errorf("OptionalSign(%U) = false", r)
		}
	}
	for _, r := range "\u093e\u094d\u0982\u09bf\u0a3e\u0bcd\u0e48\u102cबشאa1 ،" {
		if OptionalSign(r) {
			t.Errorf("OptionalSign(%U) = true", r)
		}
	}
}
