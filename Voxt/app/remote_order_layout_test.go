package main

import (
	"strings"
	"testing"

	"github.com/egoist/mygo/ui"
)

// TestFallbackSummaryNoteStaysReadable: a long If one fails summary must not
// squeeze the explanation into a one-character-wide column.
func TestFallbackSummaryNoteStaysReadable(t *testing.T) {
	note := "按你排的顺序尝试下一个，每个都会收到同样的文字"
	value := strings.Join([]string{
		"test-model-a @ localhost:9000",
		"test-model-b @ localhost:9001",
		"test-model-c @ localhost:9002",
	}, "、")
	tt := hudTester(func(c *ui.Context) {
		navRow(c, "models-order", "如果出错", note, value, func() {})
	}, 720, 240)
	frames(tt)
	r, ok := tt.Find(note)
	if !ok {
		t.Fatalf("no note in %q", tt.Texts())
	}
	if r.H > 36 {
		t.Errorf("note height = %.1f, want at most two lines", r.H)
	}
	if r.W < 240 {
		t.Errorf("note width = %.1f, want at least 240", r.W)
	}
}
