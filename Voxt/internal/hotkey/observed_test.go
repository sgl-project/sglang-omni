package hotkey

import "testing"

func TestObservedChord(t *testing.T) {
	for _, tc := range []struct {
		code  int
		flags uint64
		want  string
	}{
		{-1, 0, ""},
		{-1, nsModOption | 0x20, "LeftOption"},
		{-1, nsModOption | 0x40, "RightOption"},
		{-1, nsModFn, "Fn"},
		{0, nsModShift | 0x4, "RightShift+A"},
		{9, nsModControl | nsModOption, "Control+Option+V"},
		{96, nsModFn, "F5"},
		{53, 0, "Escape"},
	} {
		if got := ObservedChord(tc.code, tc.flags); got != tc.want {
			t.Errorf("code %d, flags %#x: %q, want %q", tc.code, tc.flags, got, tc.want)
		}
	}
}
