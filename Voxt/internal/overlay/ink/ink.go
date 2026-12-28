// Package ink is the overlay's ink check: what a picture of the overlay's
// window shows, measured from its pixels, against the face's layout
// (10-15: the pill's icon side looked wider than its waveform's, which no
// frame check saw).
// The same check reads the Tester's pictures on Linux (overlay_test.go)
// and the Mac's captures of the real window (overlay_check.go).
//
// The face is where the window is opaque (the shadow is faint); its ink
// is what is bright on it: the icon, the bars, the text (the hairline
// and the dark fill are not). Distances are in DIPs.
// note (luojiaxuan): on the light face (settings.Overlay.Dark off) the ink
// is what is dark on it instead: the text, and the icon and the bars in
// the accent.
package ink

import (
	"fmt"
	"image"
	"math"
	"runtime"
	"slices"

	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

// Want is what the face should show.
type Want struct {
	W, H int // the face's size
	// row: the pill's row is there (the icon, then the waveform or the
	// loader); even: its ink is as far from the face's left edge as from
	// its right (the waveform's: not the loader's, nor a notice's).
	Row, Even bool
	// text: a line of text under the row; scrolled: it was wider than
	// the line, so it ends at the right padding and is cut at the left.
	Text, Scrolled bool
	// lines: the wide face of live text in lines (Overlay.LiveLines): the
	// row sits in the text's padding, with or without text under it; the
	// lines themselves, left-aligned and wrapped, are not measured.
	Lines bool
	// left: the row starts at the text's padding when text or the lines'
	// face is under it (Overlay.Align "left"); else it is centred.
	Left bool
	// card: the answer card: its ink starts at its left padding and
	// ends above its bottom one, at most gap DIPs above it (no empty
	// space under a short text; a long one scrolls to the padding).
	Card bool
	Gap  float64
	// CardFill is the fill size's resolved width (layout.CardFillW), 0
	// when the card is at a fixed size: the fill size's width follows
	// the work area, so it is not one of CardSizes' literals.
	CardFill int
	// CardWidth is a width owned by the transcription preview that preceded
	// the answer. It replaces the fixed-size check for that answer.
	CardWidth int
}

// Ink is what the picture shows, in DIPs from the face's top left.
type Ink struct {
	faceW, faceH float64
	// The row's ink: the icon's (the first stroke) and the rest's, the
	// left and right edges and the middle of each, top to bottom.
	iconL, iconMid float64
	restR, restMid float64
	// The text line's ink, left and right edges (0, 0: none).
	textL, textR float64
	// All the face's ink: its left edge and its bottom.
	inkL, inkB float64
	inkT       float64
}

func (k Ink) String() string {
	s := fmt.Sprintf("face %.1f×%.1f; first ink %.1f; ink: left %.1f, %.1f above the bottom; row: left %.1f, right %.1f, icon middle %.1f, waveform middle %.1f",
		k.faceW, k.faceH, k.inkT, k.inkL, k.faceH-k.inkB, k.iconL, k.faceW-k.restR, k.iconMid, k.restMid)
	if k.textR > 0 {
		s += fmt.Sprintf("; text: left %.1f, right %.1f, %.1f wide", k.textL, k.faceW-k.textR, k.textR-k.textL)
	}
	return s
}

// Tolerances: of the layout's own sizes, and of the ink's: a glyph's ink
// is a little narrower than its advance, an edge's antialiasing.
const (
	ovInkTol     = 1.0
	ovInkSizeTol = 0.6
	// The mode's icon starts this far inside its tile (its glyph a little
	// more): the tile, too faint to be ink, is what stands on the axis.
	ovTileInset = (layout.IconSlot-14)/2 + 4
)

var ovInkTextTol = 2.0

func init() {
	if runtime.GOOS == "windows" {
		ovInkTextTol = 4.0
	}
}

// measureOverlayInk measures img, a picture of the overlay's window at
// scale pixels a DIP, the face's row padY DIPs from its top; under is
// whether something may show under the row that is not its ink.
func measureOverlayInk(img image.Image, scale float64, padY float64, row, text, under bool) (Ink, error) {
	b := img.Bounds()
	alpha := func(x, y int) uint32 { _, _, _, a := img.At(x, y).RGBA(); return a >> 8 }
	light := lightFace(img)
	bright := func(x, y int) bool {
		r, g, bl, a := img.At(x, y).RGBA()
		if a>>8 < 128 {
			return false
		}
		if light {
			return luma(r, g, bl, a) < 150
		}
		// Unpremultiplied, the least channel: white ink, not the fill.
		m := min(r, g, bl) * 255 / max(a, 1)
		return m > 150
	}
	x0, x1, y0, y1 := b.Max.X, b.Min.X-1, b.Max.Y, b.Min.Y-1
	for y := b.Min.Y; y < b.Max.Y; y++ {
		for x := b.Min.X; x < b.Max.X; x++ {
			if alpha(x, y) > 128 {
				x0, x1, y0, y1 = min(x0, x), max(x1, x), min(y0, y), max(y1, y)
			}
		}
	}
	if x1 < x0 {
		return Ink{}, fmt.Errorf("no face")
	}
	k := Ink{}
	k.faceW, k.faceH = float64(x1+1-x0)/scale, float64(y1+1-y0)/scale
	inset := int(math.Ceil(2 * scale)) // past the hairline
	// The card's bottom-right corner (32 points) is not where its content
	// ends: a size button sat there until the
	// cards resized from their edges (#4800).
	// shortcut: still left out, as the always-shown scroll thumb can end there; drop it once a long card's check passes without it.
	corner := int(math.Ceil(32 * scale))
	il, ib, it := math.MaxInt, -1, math.MaxInt
	for y := y0 + inset; y <= y1-inset; y++ {
		for x := x0 + inset; x <= x1-inset; x++ {
			if bright(x, y) && (x <= x1-corner || y <= y1-corner) {
				il, ib, it = min(il, x), max(ib, y), min(it, y)
			}
		}
	}
	if ib >= 0 {
		k.inkL, k.inkB = float64(il-x0)/scale, float64(ib+1-y0)/scale
	}
	k.inkT = float64(it-y0) / scale
	if !row {
		return k, nil
	}
	// The row: its band, the columns that have ink in it, split at the
	// first gap wider than 6 DIPs (the icon's slot, the gap, the bars'
	// air: 12 or more; a glyph's own gaps are narrower).
	// The row's band only: the pill's thin line is under it (LineY).
	rowTop, rowBottom := y0+int(math.Round(padY*scale)), y0+int(math.Round((padY+layout.RowH)*scale))
	// The mode's icon and the stop square are green on
	// either face, so the row also counts green over red; the tint behind
	// the icon and the face's edge do not.
	rowInk := func(x, y int) bool {
		if bright(x, y) {
			return true
		}
		r, g, bl, a := img.At(x, y).RGBA()
		over := (int(min(g, bl)) - int(r)) * 255 / int(max(a, 1))
		l := luma(r, g, bl, a)
		return a>>8 >= 128 && over > 60 && (light && l < 215 || !light && l > 90)
	}
	var cols []int
	for x := x0 + inset; x <= x1-inset; x++ {
		for y := max(rowTop, y0+inset); y < rowBottom; y++ {
			if rowInk(x, y) {
				cols = append(cols, x)
				break
			}
		}
	}
	if len(cols) == 0 {
		return k, fmt.Errorf("no ink in the row")
	}
	split := len(cols)
	for i := 1; i < len(cols); i++ {
		if float64(cols[i]-cols[i-1]) > 6*scale {
			split = i
			break
		}
	}
	if split == len(cols) {
		return k, fmt.Errorf("the row's ink is one stroke")
	}
	mid := func(xa, xb int) float64 {
		ya, yb := math.MaxInt, -1
		for x := xa; x <= xb; x++ {
			for y := max(rowTop, y0+inset); y < rowBottom; y++ {
				if rowInk(x, y) {
					ya, yb = min(ya, y), max(yb, y)
				}
			}
		}
		return (float64(ya+yb+1)/2 - float64(y0)) / scale
	}
	k.iconL = float64(cols[0]-x0) / scale
	k.iconMid = mid(cols[0], cols[split-1])
	k.restR = float64(cols[len(cols)-1]+1-x0) / scale
	// The rest's middle is its last stroke's, the controls' (the pill's row
	// ends in them): the words before them have descenders.
	last := split
	for i := len(cols) - 1; i > split; i-- {
		if float64(cols[i]-cols[i-1]) > 6*scale {
			last = i
			break
		}
	}
	k.restMid = mid(cols[last], cols[len(cols)-1])
	if text {
		lineTop := rowBottom + int(math.Round(2*scale))
		tl, tr := math.MaxInt, -1
		for y := lineTop; y <= y1-inset; y++ {
			for x := x0 + inset; x <= x1-inset; x++ {
				if bright(x, y) {
					tl, tr = min(tl, x), max(tr, x)
				}
			}
		}
		if tr < 0 {
			return k, fmt.Errorf("no ink in the text's line")
		}
		k.textL, k.textR = float64(tl-x0)/scale, float64(tr+1-x0)/scale
	}
	return k, nil
}

// note (luojiaxuan): luma is the unpremultiplied colour's brightness, 0-255.
func luma(r, g, b, a uint32) float64 {
	a = max(a, 1)
	return (0.2126*float64(r) + 0.7152*float64(g) + 0.0722*float64(b)) * 255 / float64(a)
}

// note (luojiaxuan): lightFace says whether the face, the window's opaque
// pixels on the whole, is light.
func lightFace(img image.Image) bool {
	b := img.Bounds()
	var sum float64
	n := 0
	for y := b.Min.Y; y < b.Max.Y; y++ {
		for x := b.Min.X; x < b.Max.X; x++ {
			r, g, bl, a := img.At(x, y).RGBA()
			if a>>8 > 200 {
				sum += luma(r, g, bl, a)
				n++
			}
		}
	}
	return n > 0 && sum/float64(n) > 128
}

// Check measures img and says what is wrong with it: the
// face's size, the row's sides, its middle, the text's sides.
func Check(img image.Image, scale float64, want Want) (Ink, []string) {
	padY := float64(layout.PillPadY)
	if want.Text || want.Lines {
		padY = layout.LivePadY
	}
	k, err := measureOverlayInk(img, scale, padY, want.Row, want.Text, want.Lines)
	if err != nil {
		return k, []string{err.Error()}
	}
	var bad []string
	failf := func(format string, args ...any) { bad = append(bad, fmt.Sprintf(format, args...)) }
	if math.Abs(k.faceW-float64(want.W)) > ovInkSizeTol || math.Abs(k.faceH-float64(want.H)) > ovInkSizeTol {
		failf("the face is %.1f×%.1f, not %d×%d", k.faceW, k.faceH, want.W, want.H)
	}
	if want.Card {
		if want.CardWidth > 0 {
			if math.Abs(k.faceW-float64(want.CardWidth)) > ovInkSizeTol {
				failf("the card is %.1f wide, not its preview's width %d", k.faceW, want.CardWidth)
			}
		} else {
			cardWidth := func(s layout.CardSize) bool { return math.Abs(k.faceW-float64(s.W)) <= ovInkSizeTol }
			fill := want.CardFill > 0 && math.Abs(k.faceW-float64(want.CardFill)) <= ovInkSizeTol
			fill = fill || cardWidth(layout.CardSize{W: layout.CardLongW})
			if !fill && !slices.ContainsFunc(layout.CardSizes[:], cardWidth) {
				failf("the card is %.1f wide, not a card size's width (%v, fill %d)", k.faceW, layout.CardSizes, want.CardFill)
			}
		}
		// The first row now contains the result and the close button.
		if k.inkT < 7 || k.inkT > layout.CardPadTop+layout.CardBtn/2 {
			failf("first ink %.1f from the top", k.inkT)
		}
		// The icon's glyph sits a little inside its slot.
		if k.inkL < layout.CardPadX-ovInkTol || k.inkL > layout.CardPadX+4 {
			failf("the card's ink starts %.1f from its left edge, not %d", k.inkL, layout.CardPadX)
		}
		under := k.faceH - k.inkB
		if under < layout.CardPadY-ovInkTextTol || under > layout.CardPadY+want.Gap {
			failf("the card's ink ends %.1f above its bottom edge, not %d to %.0f", under, layout.CardPadY, layout.CardPadY+want.Gap)
		}
	}
	if !want.Row {
		return k, bad
	}
	left, right := k.iconL, k.faceW-k.restR
	// note (luojiaxuan): a left-aligned face starts its row at the text's padding when
	// text is under it or the lines' wide face shows (overlayPill); the
	// icon's glyph sits a little inside its slot.
	start := want.Left && (want.Text || want.Lines)
	switch {
	case start && (left < layout.LivePadX || left > layout.LivePadX+ovTileInset):
		failf("the row's ink starts %.1f from the left edge, not %d", left, layout.LivePadX)
	case !start && want.Even && math.Abs(left-right) > ovInkTol:
		failf("the row's ink is %.1f from the left edge, %.1f from the right", left, right)
	}
	if d := k.iconMid - k.restMid; math.Abs(d) > ovInkTol {
		failf("the icon's middle is %.1f, the waveform's %.1f", k.iconMid, k.restMid)
	}
	if rowMid := padY + layout.RowH/2; math.Abs(k.restMid-rowMid) > ovInkTol {
		failf("the row's middle is %.1f, not %.1f", k.restMid, rowMid)
	}
	if !want.Text {
		return k, bad
	}
	tl, tr := k.textL, k.faceW-k.textR
	switch {
	case want.Scrolled:
		// The newest words end at the right padding; the oldest go under
		// the left one, fading.
		if math.Abs(tr-layout.LivePadX) > ovInkTextTol || tl < layout.LivePadX-ovInkTol {
			failf("the scrolled text is %.1f from the left edge, %.1f from the right (%d)", tl, tr, layout.LivePadX)
		}
		if math.Abs(k.faceW-layout.LiveMaxW) > ovInkSizeTol {
			failf("the face with long text is %.1f wide, not %d", k.faceW, layout.LiveMaxW)
		}
	default:
		// The text starts at the left padding on either alignment.
		if tl < layout.LivePadX-ovInkTol || tl > layout.LivePadX+ovInkTextTol {
			failf("the text is %.1f from the left edge, not %d", tl, layout.LivePadX)
		}
		// As wide as the text and the padding (its ink a little narrower
		// than its advance), or else as the row and the padding (the
		// icon's ink a little inside its slot, the bars' in theirs).
		byText := k.faceW-(k.textR-k.textL+2*layout.LivePadX) <= 2*ovInkTextTol
		// The stop square sits (CtrlBtn-StopD)/2 inside its button.
		byRow := left <= layout.LivePadX+ovTileInset && right <= layout.LivePadX+(layout.CtrlBtn-layout.StopD)/2+ovInkTol
		if !byText && !byRow {
			failf("the face is %.1f wide, wider than its text (%.1f) and its row", k.faceW, k.textR-k.textL)
		}
		if tl < layout.LivePadX-ovInkTol {
			failf("the text is cut: %.1f from the left edge", tl)
		}
	}
	return k, bad
}
