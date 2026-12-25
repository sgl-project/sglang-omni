// Package layout is the overlay's geometry, as pure numbers: the sizes of
// the pill, the live text, a notice and the answer card (Voxt's, in DIPs),
// the shadow's margin, the face's width for its texts, its window's frame
// and place on the display (anchored to an edge), the waveform's bars and
// the loader's dots. Package main's overlay draws with them; the ink check
// (internal/overlay/ink) measures pictures against them. No MyGo UI: only
// mygo.Rectangle, the display's geometry.
package layout

import (
	"math"
	"time"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// The face's shadow: small, and whole. The window adds Pad around the
// face for it (the window has none: macOS would draw its rectangle's):
// the blur's reach plus the offset, the side it falls on.
const (
	ShadowY    = 4
	ShadowBlur = 12
	Pad        = ShadowBlur + ShadowY + 2
)

// Sizes of the overlay's face, in DIPs: Voxt's (WaveformView.swift).
const (
	// Border is the face's hairline. MyGo's boxes are border boxes: it
	// takes this much from each side of the face's content, so the
	// paddings inside the face are Voxt's less it. (10-15: they were not,
	// and the pill's row overflowed its content box to the right and
	// down, a point each: the icon's side looked wider than the
	// waveform's.)
	Border = 1
	// The row: the feature's icon (IconSize) centred in its slot, Gap,
	// the waveform (its 16 bars, WaveW wide) or the loader centred in its
	// slot; RowH high.
	IconSlot  = 22
	IconSize  = 14
	Gap       = 10
	WaveSlotW = 94 // the meeting overlay's; the voice pill has a thin line instead
	RowH      = 28
	// The pill's row ends in its controls:
	// cancel and stop, CtrlBtn each, CtrlGap apart (CtrlW); while it works
	// only cancel. The stop square is StopD wide. Its thin line runs LineY
	// under the row.
	CtrlBtn = 24
	CtrlGap = 4
	CtrlW   = 2*CtrlBtn + CtrlGap
	StopD   = 8
	LineY   = 4
	// The hint after the mode's name ("Tab to switch mode") and the
	// language chip of Translate ("中文 → English", ChipPadX either side,
	// ChipH high).
	HintSize = 11
	ChipPadX = 7
	ChipH    = 20
	RowW     = IconSlot + Gap + CtrlW
	// The pill, without text: the row, PillPadX and PillPadY around
	// it: 106 × 48.
	PillPadX = 14
	PillPadY = 10
	PillW    = RowW + 2*PillPadX
	PillH    = RowH + 2*PillPadY
	// Working, the bar is a capsule WorkH high holding only the glowing
	// word, WorkPadX in from its left; its
	// cancel (once it is slow) ends WorkEndPad in from the right, so that its ×
	// sits WorkPadX in. WorkGap is between its parts.
	WorkH      = 36
	WorkPadX   = 18
	WorkEndPad = WorkPadX - CtrlBtn/2
	WorkGap    = 8
	WorkSize   = 13
	// With live text: the row, LiveGap, one line of the text (LiveSize,
	// medium, LineH high) as wide as it is up to LiveTextW, from the
	// left, the pill's padding around them (one axis): as wide as
	// the wider of the two, at most 288, and LiveH high.
	LivePadX   = PillPadX
	LivePadY   = PillPadY
	LiveGap    = 8
	LineH      = 20
	LiveSize   = 14
	LiveWeight = 400
	LiveTextW  = 260
	LiveMaxW   = LiveTextW + 2*LivePadX
	LiveH      = RowH + LiveGap + LineH + 2*LivePadY
	FadeW      = 16 // the line's left edge fades out over this, scrolled
	// With Overlay.LiveLines: the capture bar is LinesW wide, or as wide
	// as the user drags it, from LinesMinW; its text wraps at LinesTextW from the first word, and
	// the bar grows by its lines up to LinesMax of them (LineH each); past
	// that they scroll in it, the newest showing. With no text the bar is
	// its row alone (PillH).
	LinesTextW = 480
	LinesW     = LinesTextW + 2*LivePadX
	LinesMinW  = 330
	LinesMax   = 10
	// After the waveform in the row, Gap before the matched group's name
	// (SceneSize, at most SceneMaxW wide).
	SceneSize = 11
	SceneMaxW = 88
	// The quote of the selection a recording goes over: a chip after the
	// feature's name, its text (QuoteSize) on one line, QuotePadX either
	// side, QuoteH high, at most QuoteMaxW wide; the end fades out.
	QuoteSize  = 11
	QuotePadX  = 7
	QuoteH     = 20
	QuoteMaxW  = 156
	QuoteIconW = 16 // the quote mark before the text, its gap
	QuoteMinW  = 56 // where a full row squeezes it (pillRowFit)
	// A notice: the icon's slot, Gap, its line (NoticeSize), the
	// arrow of an action, in the pill's padding; NoticeW to NoticeW2
	// wide.
	NoticeSize = 13
	ovArrowW   = 8 + 14
	NoticeW    = 200
	NoticeW2   = 420
	// Tick paces the waveform and the loader (Voxt's 20 per second);
	// FadeStep the fade after an insert (two steps, then hidden).
	Tick     = 50 * time.Millisecond
	FadeStep = 50 * time.Millisecond
	// A result card: opening long, growing by a line, closing; its fade in
	// with less motion.
	CardUnfold = 420 * time.Millisecond
	CardGrow   = 240 * time.Millisecond
	CardFold   = 200 * time.Millisecond
	CardAppear = 120 * time.Millisecond
	// Its lines come in one after another, all within CardLinesIn.
	CardLineIn    = 320 * time.Millisecond
	CardLineAfter = 45 * time.Millisecond
	CardLinesIn   = 600 * time.Millisecond
)

// Frame is the window's frame for a face of w × h in the work area
// wa: centred, its anchor edge (the bottom, or the top) Overlay.Margin
// from the work area's, the shadow's margin around the face.
func Frame(wa mygo.Rectangle, o settings.Overlay, w, h int) mygo.Rectangle {
	at := DefaultAnchor(wa, o)
	return at.Frame(at.OpensUp(wa), w, h)
}

// Anchor is the voice panel's place: the middle of its top edge while it is
// a pill. A card opens down from there with the same top edge, or up, with
// the pill's bottom edge.
type Anchor struct{ X, Y float64 }

// DefaultAnchor is where the settings have the panel in the work area wa.
func DefaultAnchor(wa mygo.Rectangle, o settings.Overlay) Anchor {
	margin := math.Round(o.Margin)
	at := Anchor{X: float64(wa.X) + float64(wa.Width)/2, Y: float64(wa.Y) + margin}
	if o.Position != "top" {
		at.Y = float64(wa.Y+wa.Height-PillH) - margin
	}
	return at
}

// AnchorOf is the place of a panel whose window has frame.
func AnchorOf(frame mygo.Rectangle, up bool) Anchor {
	at := Anchor{X: float64(frame.X) + float64(frame.Width)/2, Y: float64(frame.Y + Pad)}
	if up {
		at.Y = float64(frame.Y + frame.Height - Pad - PillH)
	}
	return at
}

// Settle is the place that keeps a window at frame where it is; up is the
// way it opened so far, which it keeps when the place allows it.
func Settle(wa, frame mygo.Rectangle, up bool) Anchor {
	at := AnchorOf(frame, up)
	if at.OpensUp(wa) != up {
		return AnchorOf(frame, !up)
	}
	return at
}

// OpensUp says whether a card opens up: under p there is no room for the
// highest one. It hangs on the place alone, so a card being written never
// turns round.
func (p Anchor) OpensUp(wa mygo.Rectangle) bool {
	return float64(wa.Y+wa.Height)-p.Y < float64(CardLimit(wa.Height))
}

// Frame is the window's frame for a face of w × h at p, the shadow's margin
// around the face.
func (p Anchor) Frame(up bool, w, h int) mygo.Rectangle {
	const eps = 1e-6 // p comes from parts of the screen: 299.9999… is 300
	y := int(math.Floor(p.Y + 0.5 + eps))
	if up {
		y += PillH - h
	}
	return mygo.Rectangle{X: int(math.Floor(p.X-float64(w)/2+eps)) - Pad, Y: y - Pad, Width: w + 2*Pad, Height: h + 2*Pad}
}

// LoaderDotsW is the working pill's loader: five dots of 5, 4 apart.
const LoaderDotsW = 5*5 + 4*4

// RowWidth is the width of the pill's row before the recording time: the
// icon and waveform, then the group's name when one matched (scene DIPs wide,
// at most SceneMaxW; 0 for none).
func RowWidth(scene float32) int {
	w := RowW
	if scene > 0 {
		w += Gap + int(math.Ceil(float64(min(scene, SceneMaxW))))
	}
	return w
}

// LiveWidth is the face's width with live text text DIPs wide under a
// row row DIPs wide: the wider of the two, the text at most
// LiveTextW, and the padding (Voxt's).
func LiveWidth(row int, text float32) int {
	line := int(math.Ceil(float64(min(text, LiveTextW))))
	return max(row, line) + 2*LivePadX
}

// LinesHeight is the face's height with live text wrapped in lines
// (Overlay.LiveLines) text DIPs high: the row, LiveGap, the lines up to
// LinesMax of them, and the padding.
func LinesHeight(text float32) int {
	lines := min(int(math.Ceil(float64(text))), LinesMax*LineH)
	return RowH + LiveGap + max(lines, LineH) + 2*LivePadY
}

// NoticeWidth fits a notice's line, text DIPs wide: the pill's padding,
// the icon, the text, the arrow of an action; at least NoticeW, at most
// NoticeW2.
func NoticeWidth(text float32, action bool) int {
	w := 2*PillPadX + IconSlot + Gap + int(math.Ceil(float64(text)))
	if action {
		w += ovArrowW
	}
	return min(max(w, NoticeW), NoticeW2)
}

// Sizes of the answer card, in DIPs: Voxt's (WaveformAnswerCard.swift,
// WaveformView.swift).
const (
	// AnswerW is the card's width, every card's: 440, the least that
	// holds the widest header (Translation, the language's name at its
	// widest, Insert, Copy, Close). Voxt's card fills its 560 window
	// (measured on the Mac, 10-15); the user found it too wide, then 480
	// too (10-15, third round).
	AnswerW  = 440
	CardPadX = 18
	CardPadY = 16 // under the text (Voxt's)
	// The header: CardPadTop over it, CardRuleTop under it to the
	// rule, the same (10-15: Voxt's 16 and 8 left twice as much room over
	// the header as under it, which the user saw as off); the rule stays
	// at Voxt's 48.
	CardPadTop  = 12
	CardHeadH   = 24
	CardHeadGap = 12 // between the header's items
	CardRuleTop = 12 // the header to the rule
	CardRuleGap = 10 // the rule to the text
	// CardBodyMax is the least text a card shows before it scrolls, on a
	// work area too short to hold more (Voxt's).
	CardBodyMax = 220
	// CardInset is the scroller's room right of the card's text, in the
	// card's padding: the text keeps CardPadX on both sides (it had
	// CardInset more on its right, which looked off centre).
	CardInset = 10
	CardBodyW = AnswerW - 2*CardPadX
	// The answer card's footer: CardFootGap under the text, its
	// buttons CardFootH high.
	CardFootGap = 12
	CardFootH   = 28
	// CardChrome is the answer card's height without its text.
	CardChrome = CardPadTop + CardFootGap + CardFootH + CardPadY
	// CardSessionsH is how much taller the session row makes the card
	// (two sessions or more, #4005): the row takes the rule's place and
	// carries the rule after its last chip.
	CardSessionsH = 14
	CardMsgGap    = 8
	CardMsgH      = 16
	// CardAttachH is the height of the row that says which picture went
	// to the language model (a thumbnail 24 high, its gap).
	CardAttachH = 28
	// CardAttachThumb is a thumbnail's size in that row.
	CardAttachThumb = 24
	// CardMaxH is the highest card on such a work area: CardBodyMax of
	// text, and a line.
	CardMaxH = CardChrome + CardBodyMax + CardMsgGap + CardMsgH

	CardIcon      = 20
	CardTitleSize = 15
	CardHeadSize  = 12 // a small face's name (cardHead)
	CardNoteSize  = 12 // a line about the content (cardNote)
	CardRowSize   = 13 // a menu's row (cardRow)
	CardHintSize  = 11 // a count, a hint, a button's word (cardHint)

	MeetingCaption    = 22 // Subtitles, on the meeting card
	MeetingCaptionSub = 17 // their translation
	MeetingMenuHint   = 11.5
	CardTextSize      = 14
	CardTextWeight    = 500
	CardBtn           = 24
	CardBtnIcon       = 15
	CardLangMaxW      = 128 // the language's name in its capsule, at most (Voxt 92: "Simplified Chinese" did not fit)
	CardWaveW         = 96  // a conversation's waveform

	// A long result (longResult) opens as a sheet of paper: CardLongW wide,
	// its text larger, its paragraphs CardParaGap apart, CardLongPadX from
	// the left edge and clear of the × at the right.
	CardLongW     = 560
	CardLongSize  = 15
	CardLongLine  = 24 // 1.6 times the size
	CardParaGap   = 10
	CardLongPadX  = 20
	CardLongPadR  = 44
	CardLongTextW = CardLongW - CardLongPadX - CardLongPadR
	// CardFadeShare is how much of a text that goes on is faded, from its foot.
	CardFadeShare = 0.18
	cardMaxH      = 420 // a card's height at most, and cardMaxShare of the screen's
	cardMaxShare  = 0.4

	// What the text was translated from, over a long one: a line, and on a
	// click up to CardSourceLines lines of it.
	CardSourceH     = 16
	CardSourceGap   = 8
	CardSourceSize  = 13
	CardSourceLine  = 20
	CardSourceLines = 6

	CaptionSourceSize      = 23
	CaptionTranslationSize = 21

	// A conversation's bubbles.
	BubbleW         = 340
	BubblePadX      = 12
	BubblePadY      = 10
	BubbleGap       = 14
	BubbleTitleGap  = 7
	BubbleTextSize  = 13
	BubbleTitleSize = 11
	BubbleRadius    = 14

	ProblemIcon = 16
	ProblemGap  = 8
)

// CardSize is a size of the answer card (settings.Features.CardSizes);
// its height follows its text. W is the width, or 0 for fill: as wide
// as the work area leaves room for (CardFillW).
type CardSize struct{ W int }

// CardSizes are the card's sizes, by settings.Features.CardSize: small
// (Voxt's 440), medium and large, for long answers (#3644 FB41: an
// explained PR was hard to read in the small one), and fill, for a
// card as wide as the screen (the large card was still narrow on a big
// display).
var CardSizes = [...]CardSize{{AnswerW}, {600}, {760}, {}}

// CardLimit is the most a card's height grows to in a work area
// workAreaHeight high; past it the text scrolls.
func CardLimit(workAreaHeight int) int {
	return min(cardMaxH, int(cardMaxShare*float64(workAreaHeight)))
}

// CardFillW is the fill size's width in the work area wa. It never makes
// the card narrower when the largest fixed size already fits; past that it
// leaves the frame's margins (Overlay.Margin and the shadow's Pad on each side).
func CardFillW(wa mygo.Rectangle, margin float64) int {
	availableWidth := wa.Width - 2*(int(math.Round(margin))+Pad)
	fitWidth := max(AnswerW, wa.Width-2*Pad)
	return max(AnswerW, availableWidth, min(CardSizes[len(CardSizes)-2].W, fitWidth))
}

// FitFace is a saved face size, w by h, kept to what the card allows on the
// work area: at least its least size (a smaller card shares Rewrite's size),
// at most the fill width and the area's height (a size saved on a larger
// display). An unknown area bounds only the least size.
func FitFace(w, h, minW, minH int, area mygo.Rectangle, margin float64) (int, int) {
	w, h = max(w, minW), max(h, minH)
	if area.Width > 0 && area.Height > 0 {
		w = min(w, CardFillW(area, margin))
		h = min(h, max(area.Height-int(math.Round(margin))-Pad, minH))
	}
	return w, h
}

// Width is the size's width in the work area: the fixed one, or
// CardFillW for fill.
func (s CardSize) Width(wa mygo.Rectangle, margin float64) int {
	if s.W > 0 {
		return s.W
	}
	return CardFillW(wa, margin)
}

// BubbleTextWidth fits a Rewrite input's text, heading and selection widths,
// rounded up to whole DIPs and capped at the conversation bubble's maximum.
func BubbleTextWidth(text, title, quote, maxWidth float32) float32 {
	return min(float32(math.Ceil(float64(max(text, title, quote)))), maxWidth)
}

// Bars of the waveform (Voxt's): WaveW wide in all, centred in the
// waveform's slot.
const (
	WaveBarW    = 3.2
	WaveBarGap  = 2.5
	WaveBarR    = 1.5
	WaveBarMinH = 3.2
	WaveBarMaxH = 22
	WaveW       = session.Bars*WaveBarW + (session.Bars-1)*WaveBarGap // 88.7
)

// Wave is the waveform's bars, 0–1 each, the newest last.
type Wave = [session.Bars]float64

// WaveBars turns the last levels (session.Level, oldest first, about 20
// a second) into the bars' heights, 0–1: each level lifted so that quiet
// speech shows and room noise does not, then followed quickly as it rises
// and slowly as it falls (Voxt's waveform: rise 0.82, fall 0.24 a frame),
// so the bars swell with a word and ebb after it. Missing levels (the
// recording's first second) are 0.
func WaveBars(levels []float64) Wave {
	var out Wave
	pad := session.Bars - len(levels)
	if pad < 0 {
		levels, pad = levels[-pad:], 0
	}
	s := 0.0
	for i := range session.Bars {
		x := 0.0
		if i >= pad {
			x = levels[i-pad]
		}
		s = waveFollow(s, x)
		out[i] = s
	}
	return out
}

// waveFollow is the bar after s for the next level: lifted, then met
// quickly from below and slowly from above.
func waveFollow(s, level float64) float64 {
	x := waveLift(level)
	if x >= s {
		s += (x - s) * 0.82
	} else {
		s += (x - s) * 0.24
	}
	return min(max(s, 0), 1)
}

// waveLift maps a level (0 at −60 dBFS, 1 at 0 dBFS) to a bar: below
// −48 dBFS (a room) nothing, full at −12 dBFS, eased so that speech at
// −35 dBFS still stands up.
func waveLift(v float64) float64 {
	g := min(max((v-0.2)/0.6, 0), 1)
	return math.Pow(g, 0.8)
}

// WaveIdle is a quiet bar's breath: up to 1.6 DIPs, a slow wave along
// the bars (1.6 s), gone as the bar rises.
func WaveIdle(i int, v, phase float64) float64 {
	quiet := max(0, 1-v*8)
	return quiet * 1.6 * (0.5 + 0.5*math.Sin(2*math.Pi*phase/1.6+float64(i)*0.55))
}

// LoaderDot is a loader dot's scale and opacity at t seconds: it swells
// and brightens over the first 30 % of a 1.2 s cycle, shrinks and fades
// over the next 30 %, and rests.
func LoaderDot(t float64) (scale, alpha float64) {
	p := math.Mod(t, 1.2) / 1.2
	if p < 0 {
		p++
	}
	switch {
	case p < 0.3:
		u := p / 0.3
		return 0.6 + 0.7*u, 0.15 + 0.85*u
	case p < 0.6:
		u := (p - 0.3) / 0.3
		return 1.3 - 0.7*u, 1 - 0.85*u
	}
	return 0.6, 0.15
}

// MicRing is the starting microphone's ring at t seconds: a ping that
// grows from the icon (MicRingMin) to MicRingMax over 1.2 s, fading out;
// still (without motion), at 22 and 0.35.
func MicRing(t float64, motion bool) (d, alpha float64) {
	if !motion {
		return 22, 0.35
	}
	p := math.Mod(t, 1.2) / 1.2
	if p < 0 {
		p++
	}
	ease := 1 - (1-p)*(1-p) // ease out
	return MicRingMin + (MicRingMax-MicRingMin)*ease, 0.6 * (1 - p)
}

// MicPulse is the starting microphone icon's opacity and scale at t
// seconds (Voxt's initializing icon: 1.25 s each way, ease in and out);
// still, 0.7 and 1.
func MicPulse(t float64, motion bool) (alpha, scale float64) {
	if !motion {
		return 0.7, 1
	}
	u := 0.5 - 0.5*math.Cos(2*math.Pi*t/2.5)
	return 0.55 + 0.43*u, 0.94 + 0.1*u
}

// The ring's diameters: the icon's size to just inside the row.
const (
	MicRingMin = IconSize
	MicRingMax = RowH - 4
)

// PopAlpha is how opaque the design draws the overlays' face.
const PopAlpha = 0.97

// FaceAlpha is how opaque the face's fill is: the design's at the default
// Overlay.Opacity, more or less see-through as the user chose, never past
// solid.
func FaceAlpha(opacity float64) float32 {
	return float32(min(max(opacity, 0.5)/settings.DefaultOpacity*PopAlpha, 1))
}
