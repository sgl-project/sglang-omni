//go:build windows

package main

import "testing"

func TestTrimParagraphMark(t *testing.T) {
	tests := []struct {
		text    string
		kept    string
		dropped int
	}{
		{"请在周五之前把季度报告发给我，谢谢。\r", "请在周五之前把季度报告发给我，谢谢。", 1},
		{"in a cell\r\a", "in a cell", 2},
		{"first\rsecond\r", "first\rsecond", 1},
		{"mid-sentence", "mid-sentence", 0},
		{"\r", "", 1},
	}
	for _, test := range tests {
		kept, dropped := trimParagraphMark(test.text)
		if kept != test.kept || dropped != test.dropped {
			t.Errorf("trimParagraphMark(%q) = %q, %d; want %q, %d", test.text, kept, dropped, test.kept, test.dropped)
		}
	}
}

func TestNormalizeWordText(t *testing.T) {
	if got, want := normalizeWordText("one\rtwo\vthree\r\afour"), "one\ntwo\nthree\nfour"; got != want {
		t.Fatalf("normalizeWordText() = %q, want %q", got, want)
	}
}
