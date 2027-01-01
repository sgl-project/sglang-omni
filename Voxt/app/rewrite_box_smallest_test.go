package main

import (
	"fmt"
	"testing"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// Dragged as low as it goes, or saved lower still, a full card keeps its
// close button, microphone and Send in view and working; the lists and the
// texts give way, and each still shows something to scroll.
func TestBoxSmallestSize(t *testing.T) {
	full := func(t *testing.T, a *app) {
		a.boxPasteText("from the clipboard\n" + boxLines("copied", 5))
		for i := range 12 {
			a.boxAttach(boxJPEGOf(t, 90, 60), fmt.Sprint("p", i))
		}
		a.boxAttach(boxJPEGOf(t, 90, 60), "copied")
		a.box.imageInfo[12].Copied = true
		a.box.text = boxLines("typed", 12)
	}
	answer := func(a *app) {
		a.answer = answerCard{open: true, id: "r0", kind: store.KindRewrite, text: boxLines("answer", 30), conversation: true,
			turns: []compose.Turn{{Instruction: "write", Answer: compose.Answer{Content: boxLines("answer", 30)}}}}
		a.followUp = "r0"
	}
	recording := session.Snapshot{ID: "v1", Rev: 9, Kind: store.KindRewrite, State: session.Recording, Selection: "the selected text", Partial: boxLines("said", 12)}
	for _, tc := range []struct {
		name string
		mic  string
		s    session.Snapshot
		do   func(*testing.T, *app)
		show []string
	}{
		{"empty", "Speak", session.Snapshot{}, func(*testing.T, *app) {}, nil},
		{"everything while speaking", "Turn off the microphone", recording, full, []string{"Preview p0", "Preview copied"}},
		{"everything after a refusal", "Speak", session.Snapshot{}, func(t *testing.T, a *app) {
			full(t, a)
			a.box.session = ""
			a.box.selection = "the selected text"
			a.box.err = "The model did not take this: " + boxLines("a very long reason of the service", 12)
		}, []string{"Preview p0", "Preview copied"}},
		{"under an answer", "Ask about this", session.Snapshot{}, func(t *testing.T, a *app) { answer(a); full(t, a) }, []string{"Preview p0", "Copy"}},
		{"speaking under an answer", "Turn off the microphone", recording, func(t *testing.T, a *app) { answer(a); full(t, a) }, []string{"Preview p0"}},
	} {
		for _, scale := range []float64{.9, 1, 1.25} {
			for _, way := range []string{"dragged", "saved"} {
				t.Run(fmt.Sprint(tc.name, " ", way, " at ", scale), func(t *testing.T) {
					a, _ := recordingBox(t)
					snap(a, session.Snapshot{})
					a.box = rewriteBox{open: true, shown: true, area: mygo.Rectangle{Width: 1512, Height: 900}}
					a.prefs.Appearance.Scale = scale
					if tc.s.ID != "" {
						a.box.session = tc.s.ID
					}
					tc.do(t, a)
					if tc.s.ID != "" {
						snap(a, tc.s)
					}
					hits := map[string]int{}
					actions := a.boxActions()
					actions.close = func() { hits["Close"]++ }
					actions.micOff = func() { hits[tc.mic]++ }
					actions.speak = func() { hits[tc.mic]++ }
					actions.send = func() { hits["Send"]++ }
					tt := hudTester(func(c *ui.Context) {
						scaledCardView(scale, func(c *ui.Context) {
							state := a.boxViewState()
							state.Motion = false
							rewriteBoxView(c, state, actions, &a.box.ui)
						})(c)
					}, boxWinW, boxWinH)
					fitBox(a, tt)
					if way == "saved" {
						a.prefs.Features.CardFrames = map[string]settings.CardFrame{string(store.KindRewrite): {W: 508, H: 1}}
					} else {
						a.resizeBox(cardEdgeBottom, 0, -2000)
					}
					fitBox(a, tt)
					w, h := a.boxFace()
					s := float32(scale)
					foot, side := (layout.Pad+float32(h)-layout.CardPadY)*s+1, (layout.Pad+float32(w)-layout.CardPadX)*s+1
					for _, label := range append([]string{"Close", tc.mic, "Send"}, tc.show...) {
						r := boxFind(t, tt, label)
						if r.Y < layout.Pad*s || r.X+r.W > side || label != "Preview p0" && label != "Preview copied" && r.Y+r.H > foot || r.Y+10*s > foot {
							t.Errorf("%s at %+v is outside a face of %d by %d", label, r, w, h)
						}
					}
					for _, label := range []string{"Close", tc.mic, "Send"} {
						if label == "Send" && !a.boxViewState().CanSend {
							continue
						}
						click(t, tt, label)
						if hits[label] != 1 {
							t.Errorf("a click on %s in a face %d high does %v", label, h, hits)
						}
					}
				})
			}
		}
	}
}
