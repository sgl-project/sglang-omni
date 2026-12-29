package main

import (
	"testing"
	"time"
)

// TestRewriteBoxFitWaitsForSheetToSettle: while the answer sheet grows, the
// drawn face is an intermediate animation height. Feeding that height back
// as the content's fit would cancel the growth before the answer is visible.
func TestRewriteBoxFitWaitsForSheetToSettle(t *testing.T) {
	a, _, _ := newTestApp(t)
	var posted []func()
	a.postQueue = func(fn func()) { posted = append(posted, fn) }

	a.ov.native = true // motion is on, as it is in the native card
	a.box = rewriteBox{open: true, shown: true, area: ovTestArea, fitH: 400}
	w, h := a.boxFace()
	face := &a.box.ui.face
	face.session = "ask"
	face.w, face.h = float32(w), 173
	face.from, face.to = [2]float32{float32(w), 173}, [2]float32{float32(w), float32(h)}
	face.at, face.dur = time.Now(), time.Second

	tt := hudTester(a.boxView, boxWinW, boxWinH)
	frames(tt)
	for len(posted) > 0 {
		fn := posted[0]
		posted = posted[1:]
		fn()
	}
	if a.box.fitH != 400 {
		t.Fatalf("the animated height replaced the content height: %d", a.box.fitH)
	}
}
