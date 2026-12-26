//go:build darwin

package learn

import "testing"

func TestChineseCorrections(t *testing.T) {
	for _, tc := range []struct{ before, after, term, heard string }{
		{"请打开微新", "请打开微信", "微信", "微新"},
		{"打开蓝牙耳几", "打开蓝牙耳机", "蓝牙耳机", "蓝牙耳几"},
		{"请把内容发到企业微新群里", "请把内容发到企业微信群里", "", ""},
		{"先调整文字的大小", "先调整Text的大小", "", ""},
		{"我觉得还不错", "我认为还不错", "", ""},
		{"我们明天见面", "我们今天见面", "", ""},
		{"请看这个接口", "请修改那个接口", "", ""},
	} {
		s, why := suggestionFromEdit(tc.before, tc.before, tc.after)
		if s.Term != tc.term || tc.heard != "" && (len(s.Heard) != 1 || s.Heard[0] != tc.heard) {
			t.Errorf("%q → %q: got %+v (%s), want %q heard as %q", tc.before, tc.after, s, why, tc.term, tc.heard)
		}
	}
}
