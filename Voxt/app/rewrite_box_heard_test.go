package main

import (
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestRewriteVoicePreview locks the composer's design: the text field above,
// always the user's, and under it what is said. The preview grows to six
// lines, then keeps its height and shows the newest words, unless the user
// scrolled up to read the earlier ones.
func TestRewriteVoicePreview(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.box = rewriteBox{open: true, shown: true, session: "v1", text: "Typed.", area: ovTestArea}
	tt := hudTester(a.boxView, boxWinW, boxWinH)
	rev := uint64(0)
	say := func(lines int) (scrollH, y, end float32) {
		t.Helper()
		rev++
		words := strings.TrimSpace(strings.Repeat("word\n", lines))
		snap(a, session.Snapshot{ID: "v1", Rev: rev, Kind: store.KindRewrite, State: session.Recording, Partial: words})
		frames(tt)
		frames(tt)
		field, ok1 := tt.Find("More text for the rewrite")
		heard, ok2 := tt.Find(words)
		send, ok3 := tt.Find("Send")
		if !ok1 || !ok2 || !ok3 {
			t.Fatalf("%d lines: the field %v, the preview %v, Send %v in %q", lines, ok1, ok2, ok3, firstTexts(tt))
		}
		s := a.box.ui.heardScroll
		if field.Y+field.H > heard.Y || heard.Y+heard.H > send.Y {
			t.Errorf("%d lines: not the field, the preview, then Send: %+v %+v %+v", lines, field, heard, send)
		}
		return heard.H, s.Y, s.MaxY
	}
	one, _, _ := say(1)
	six, _, end := say(6)
	if end > 0 || six < 5.5*one {
		t.Errorf("six lines show %.0f high, one %.0f, with %.0f to scroll", six, one, end)
	}
	ten, y, end := say(10)
	if ten != six || end <= 0 || y < end-1 {
		t.Errorf("ten lines show %.0f high, want %.0f, at %.0f of %.0f", ten, six, y, end)
	}
	// The scroll bar is dragged from its foot to its top.
	view, _ := tt.Find(strings.TrimSpace(strings.Repeat("word\n", 10)))
	bar := boxWinW - (boxWinW - view.X - view.W) + boxBarRoom - 6
	tt.Press(bar, view.Y+view.H-10)
	tt.Move(bar, view.Y-40)
	tt.Release(bar, view.Y-40)
	frames(tt)
	if y := a.box.ui.heardScroll.Y; y != 0 {
		t.Errorf("the scroll bar dragged to the top leaves the preview at %.0f", y)
	}
	if _, y, _ := say(14); y != 0 {
		t.Errorf("new words moved the lines being read to %.0f", y)
	}
	a.box.ui.heardScroll.Y = a.box.ui.heardScroll.MaxY
	frames(tt)
	if _, y, end := say(18); y < end-1 {
		t.Errorf("back at the end, the newest words are not followed: %.0f of %.0f", y, end)
	}
}
