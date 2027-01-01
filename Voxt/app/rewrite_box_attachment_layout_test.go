package main

import (
	"fmt"
	"math"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// checkBoxComposerInsideCard renders the card and then draws it at the
// height its content requested, as the native window does.
func checkBoxComposerInsideCard(t *testing.T, a *app, width int) {
	t.Helper()
	tt := hudTester(a.boxView, width, boxWinH)
	frames(tt)
	cardHeight := boxWinH
	if requested := a.box.ui.fit.posted; requested > 0 {
		cardHeight = int(math.Ceil(float64(requested))) + 2*layout.Pad
		tt.SetSize(width, cardHeight)
		frames(tt)
	}
	editor, ok := tt.Find("More text for the rewrite")
	if !ok {
		t.Fatalf("no composer in %q", firstTexts(tt))
	}
	foot := float32(cardHeight - layout.Pad)
	if editor.Y < 0 || editor.Y+editor.H > foot+0.5 {
		t.Fatalf("composer %+v crosses the card's content bottom %g", editor, foot)
	}
}

// The composer belongs to the card: attachments may make the card grow or
// its input scroll, but may never push the composer past the card's foot.
func TestBoxComposerStaysInsideCardWithAttachments(t *testing.T) {
	for _, tc := range []struct {
		name          string
		count         int
		width, height int
	}{
		{name: "no attachment"},
		{name: "one landscape", count: 1, width: 1600, height: 366},
		{name: "two pictures", count: 2, width: 1600, height: 366},
		{name: "four pictures", count: 4, width: 1600, height: 366},
		{name: "one tall picture", count: 1, width: 100, height: 2000},
		{name: "four tall pictures", count: 4, width: 100, height: 2000},
	} {
		t.Run(tc.name, func(t *testing.T) {
			a, _, _ := newTestApp(t)
			a.setSessionsOn(true)
			a.newSession()
			a.box = rewriteBox{open: true, shown: true, focusText: true, session: "v1"}
			snap(a, session.Snapshot{ID: "v1", Kind: store.KindRewrite, State: session.Recording})
			tt := hudTester(a.boxView, boxWinW, boxWinH)
			frames(tt) // open the new session before its attachment arrives
			for range tc.count {
				a.boxAttach(boxJPEGOf(t, tc.width, tc.height))
			}
			frames(tt)
			cardHeight := boxWinH
			if requested := a.box.ui.fit.posted; requested > 0 {
				cardHeight = int(math.Ceil(float64(requested))) + 2*layout.Pad
				tt.SetSize(boxWinW, cardHeight)
				frames(tt)
			}
			editor, ok := tt.Find("More text for the rewrite")
			if !ok {
				t.Fatalf("no composer in %q", firstTexts(tt))
			}
			foot := float32(cardHeight - layout.Pad)
			if editor.Y < 0 || editor.Y+editor.H > foot+0.5 {
				t.Fatalf("composer %+v crosses the card's content bottom %g with %d attachments", editor, foot, tc.count)
			}
		})
	}
}

// Different card widths keep the composer inside the same card padding.
func TestBoxComposerPaddingWithAttachment(t *testing.T) {
	for _, step := range []int{0, 1, 3} {
		t.Run(fmt.Sprintf("size-%d", step), func(t *testing.T) {
			a, _, _ := newTestApp(t)
			a.box = rewriteBox{open: true, shown: true, focusText: true, area: ovTestArea}
			a.setCardSize(string(store.KindRewrite), step)
			a.boxAttach(boxJPEGOf(t, 1600, 366))
			width, _ := a.boxFace()
			checkBoxComposerInsideCard(t, a, width+2*layout.Pad)
		})
	}
}
