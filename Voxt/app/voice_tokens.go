package main

// The voice surfaces' shape and motion. Their colours are the app's (ui_tokens.go).

import (
	"time"

	"github.com/egoist/mygo/ui"
)

// Shape, DIPs.
const (
	vRadiusKey     = 6  // key caps
	vRadiusControl = 8  // buttons, inputs
	vRadiusGroup   = 12 // input areas, menus, the inserted bar
	vRadiusCard    = 16 // the pill, the result card, the Ask card
	vLineWidth     = 1  // every thin line, on whole pixels
)

// Motion.
const (
	vInstant = 150 * time.Millisecond  // press, hover; every appearance with reduced motion
	vMorph   = 600 * time.Millisecond  // a line's length and place, the card rising, the pill folding
	vBeat    = 1200 * time.Millisecond // one swell with the voice; a line filling then closing
	vSweep   = 2400 * time.Millisecond // a light passing once; the glow passing once
)

var (
	vEaseStandard = ui.CubicBezier(0.32, 0.72, 0, 1) // every transition
	vEaseSwell    = ui.CubicBezier(0.45, 0, 0.55, 1) // loops: swelling, sliding
)
