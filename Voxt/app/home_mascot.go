package main

// Home's mascot: the brand microphone and the logo's two stars, by the
// page's title, in the day's outfit (home.OutfitOn). A click plays the next of three
// short moves: a sway with a blink, a double blink, and the stars
// twinkling with a blink. When it puts on an outfit, it sways or blinks
// twice, at random.

import (
	"math/rand/v2"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

const mascotSize = 19

// mascotLocal is what the mascot keeps from frame to frame: how many
// times it was clicked, which picks the move and plays it; the outfit it
// last put on while Home shows, how many times it put one on, which plays
// dressMove.
type mascotLocal struct {
	pokes     uint64
	worn      string
	dresses   uint64
	dressMove int
}

func homeMascot(c *ui.Context, outfit string) {
	t := c.Theme()
	k := tok(t)
	side := px(t, mascotSize)
	box := icons.MascotBox
	u := side / box[2] // one of the microphone's units, in DIPs
	// The stars stand right of the microphone's head, as in the logo.
	width := side + 60*u
	button := ui.ButtonBase(c.Key("home-mascot")).Size(width, side).Shrink(0).Label(i18n.T("Voxt mascot")).
		Margin(0, 0, 0, -px(t, 4)) // closer to the title than the header's gap
	local := ui.Local(button, "mascot", func() mascotLocal { return mascotLocal{} })
	if button.Clicked() {
		local.pokes++
	}
	if outfit != local.worn {
		local.worn = outfit
		if outfit != "" {
			local.dresses++
			local.dressMove = mascotDressMoves[rand.IntN(len(mascotDressMoves))]
		}
	}
	tl := button.Timeline("move", ui.TimelineOptions{Run: local.pokes, Paused: local.pokes == 0})
	p := tl.Tween(ui.Tween{From: 0, To: 1, Duration: mascotLength})
	pose := mascotPoseAt(int((local.pokes+mascotMoves-1)%mascotMoves), p)
	dress := button.Timeline("dress", ui.TimelineOptions{Run: local.dresses, Paused: local.dresses == 0, Delay: 300 * time.Millisecond})
	if dp := dress.Tween(ui.Tween{From: 0, To: 1, Duration: mascotLength}); local.dresses > 0 && dp < 1 {
		pose = mascotPoseAt(local.dressMove, dp)
	}
	microphone := icons.MascotMicrophone
	if pose.blink {
		microphone = icons.MascotMicrophoneBlink
	}
	at := func(x, y float32) (float32, float32) { return (x - box[0]) * u, (y - box[1]) * u }
	button.Children(func() {
		ui.Box(c).Absolute().Left(0).Top(0).Size(side, side).TransformOrigin(.5, .97).Rotate(pose.tilt).Children(func() {
			ui.Icon(c, microphone).Size(side, side).TextColor(k.Text2) // as the sidebar's icons
			for _, piece := range mascotPieces(outfit) {
				x, y := at(piece.Box[0], piece.Box[1])
				ui.Image(c, piece.SVG).Absolute().Left(x).Top(y).Size(piece.Box[2]*u, piece.Box[3]*u)
			}
		})
		x, y := at(380, -10)
		ui.Image(c, openingOrange).Absolute().Left(x).Top(y).Size(130*u, 130*u).Scale(pose.orange, pose.orange)
		x, y = at(470, 120)
		ui.Image(c, openingPeach).Absolute().Left(x).Top(y).Size(80*u, 80*u).Scale(pose.peach, pose.peach)
	})
}
