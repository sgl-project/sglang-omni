//go:build !darwin

package lang

import "testing"

func TestChinesePrimitivesUnavailable(t *testing.T) {
	if got := MandarinPinyin("微信"); got != "" {
		t.Errorf("MandarinPinyin(%q) = %q, want empty on !darwin", "微信", got)
	}
	if lo, hi, ok := ChineseWord("请打开微信", 3, 5); lo != 0 || hi != 0 || ok {
		t.Errorf("ChineseWord = (%d, %d, %v), want (0, 0, false) on !darwin", lo, hi, ok)
	}
}
