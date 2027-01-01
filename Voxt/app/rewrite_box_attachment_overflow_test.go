package main

import (
	"fmt"
	"math"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// u037CheckComposer draws the card once to measure it, then again at the
// height its content requested, as the native window does. The composer
// must stay inside that card rather than crossing its content foot.
func u037CheckComposer(t *testing.T, a *app, width int, setup func()) {
	t.Helper()
	tt := hudTester(a.boxView, width, boxWinH)
	frames(tt) // open the card before its attachment arrives
	if requested := a.box.ui.fit.posted; requested > 0 {
		tt.SetSize(width, int(math.Ceil(float64(requested)))+2*layout.Pad)
		frames(tt)
	}
	if setup != nil {
		setup()
	}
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

func u037ComposerApp(t *testing.T) *app {
	t.Helper()
	a, _, _ := newTestApp(t)
	a.box = rewriteBox{open: true, shown: true, focusText: true, session: "v1"}
	snap(a, session.Snapshot{ID: "v1", Kind: store.KindRewrite, State: session.Recording})
	return a
}

func TestBoxComposerInsideCardAttachmentMatrix(t *testing.T) {
	for _, tc := range []struct {
		name          string
		count         int
		width, height int
		selection     string
		text          string
	}{
		{name: "no attachment"},
		{name: "reported landscape", count: 1, width: 1600, height: 366},
		{name: "two landscape pictures", count: 2, width: 1600, height: 366},
		{name: "four landscape pictures", count: 4, width: 1600, height: 366},
		{name: "one tall picture", count: 1, width: 100, height: 2000},
		{name: "four tall pictures", count: 4, width: 100, height: 2000},
		{name: "selected text and picture", count: 1, width: 1600, height: 366, selection: "first line\nsecond line\nthird line\nfourth line"},
		{name: "multiline text and picture", count: 1, width: 1600, height: 366, text: "first\nsecond\nthird\nfourth\nfifth\nsixth"},
		{name: "selection multiline text and pictures", count: 4, width: 1600, height: 366, selection: "first line\nsecond line\nthird line\nfourth line", text: "first\nsecond\nthird\nfourth\nfifth\nsixth"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			a := u037ComposerApp(t)
			a.box.text = tc.text
			snap(a, session.Snapshot{ID: "v1", Kind: store.KindRewrite, State: session.Recording, Selection: tc.selection, SelectionVia: "copy"})
			width, _ := a.boxFace()
			u037CheckComposer(t, a, width+2*layout.Pad, func() {
				for range tc.count {
					a.boxAttach(boxJPEGOf(t, tc.width, tc.height))
				}
			})
		})
	}
}

func TestBoxComposerInsideCardWithSessionTabs(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.setSessionsOn(true)
	a.newSession()
	a.box = rewriteBox{open: true, shown: true, focusText: true, session: "v1"}
	snap(a, session.Snapshot{ID: "v1", Kind: store.KindRewrite, State: session.Recording})
	width, _ := a.boxFace()
	u037CheckComposer(t, a, width+2*layout.Pad, func() { a.boxAttach(boxJPEGOf(t, 1600, 366)) })
}

func TestBoxComposerInsideResultCardWithAttachment(t *testing.T) {
	for _, kind := range []store.Kind{store.KindRewrite, store.KindTranslate} {
		t.Run(string(kind), func(t *testing.T) {
			a, _, _ := newTestApp(t)
			a.box = rewriteBox{open: true, shown: true, focusText: true, area: ovTestArea}
			a.answer = answerCard{open: true, id: "r1", kind: kind, text: "A red square.", conversation: kind == store.KindTranslate}
			a.followUp = "r1" // Continue: the translation's result is this card's conversation.
			width, _ := a.boxFace()
			u037CheckComposer(t, a, width+2*layout.Pad, func() { a.boxAttach(boxJPEGOf(t, 1600, 366)) })
		})
	}
}

func TestBoxComposerInsideCardAttachmentWidthsAndScreen(t *testing.T) {
	for _, step := range []int{0, 1, 3} {
		t.Run(fmt.Sprintf("card size %d", step), func(t *testing.T) {
			a := u037ComposerApp(t)
			a.setCardSize(string(store.KindRewrite), step)
			width, _ := a.boxFace()
			u037CheckComposer(t, a, width+2*layout.Pad, func() { a.boxAttach(boxJPEGOf(t, 1600, 366)) })
		})
	}
	t.Run("short screen", func(t *testing.T) {
		a := u037ComposerApp(t)
		a.box.area = ovTestArea
		a.box.area.Height = 320
		width, _ := a.boxFace()
		u037CheckComposer(t, a, width+2*layout.Pad, func() { a.boxAttach(boxJPEGOf(t, 1600, 366)) })
	})
}
