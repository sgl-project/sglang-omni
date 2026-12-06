package main

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/pages/home"
)

// TestMascotPieces: every outfit home.OutfitOn names puts something on
// the microphone, and no outfit puts on nothing.
func TestMascotPieces(t *testing.T) {
	for _, outfit := range []string{home.OutfitChristmas, home.OutfitNewYear, home.OutfitSpring} {
		if len(mascotPieces(outfit)) == 0 {
			t.Errorf("no pieces for %q", outfit)
		}
	}
	if got := mascotPieces(""); len(got) != 0 {
		t.Errorf("%d pieces with no outfit", len(got))
	}
}

func TestMascotMovesRestAtTheirEnds(t *testing.T) {
	rest := mascotPose{orange: 1, peach: 1}
	for move := range mascotMoves {
		if got := mascotPoseAt(move, 0); got != rest {
			t.Errorf("move %d starts at %+v", move, got)
		}
		end := mascotPoseAt(move, 1)
		if end.tilt > 1e-4 || end.tilt < -1e-4 || end.blink || end.orange != 1 || end.peach != 1 {
			t.Errorf("move %d ends at %+v", move, end)
		}
		blinked := false
		for step := range 100 {
			blinked = blinked || mascotPoseAt(move, float32(step)/100).blink
		}
		if !blinked {
			t.Errorf("move %d never blinks", move)
		}
	}
}
