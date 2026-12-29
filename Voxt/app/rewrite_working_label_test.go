package main

import (
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

// The Rewrite answer's waiting place says what is actually happening:
// rewriting, not generic writing.
func TestRewriteWaitingGlowNamesRewriting(t *testing.T) {
	tt := hudTester(func(c *ui.Context) { boxGlow(c, false, 0) }, boxWinW, boxWinH)
	if !tt.HasText("Rewriting") {
		t.Fatalf("waiting glow does not say Rewriting: %v", tt.Texts())
	}
	if tt.HasText("Writing") {
		t.Fatalf("waiting glow still says generic Writing: %v", tt.Texts())
	}
}

func TestRewriteWaitingGlowKeepsBubbleSpacing(t *testing.T) {
	tt := hudTester(func(c *ui.Context) { boxGlow(c, false, 0) }, boxWinW, boxWinH)
	text, ok := tt.Find("Rewriting")
	if !ok {
		t.Fatalf("waiting glow does not say Rewriting: %v", tt.Texts())
	}
	if text.Y < layout.BubbleGap {
		t.Errorf("waiting glow starts at %.1f, want the usual %.1f-point gap below the turn bubble", text.Y, float32(layout.BubbleGap))
	}
}
