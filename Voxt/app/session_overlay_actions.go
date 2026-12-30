package main

import (
	"time"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/transfer"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/macx"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

func (a *app) copyOverlayText(text string) {
	if a.copyText != nil {
		_ = a.copyText(text)
		return
	}
	_ = mygo.Clipboard.Write(transfer.TextData(text))
}

// copyAnswer copies the card's text. A Transcribe or Translate card is done
// with then: it closes and Copied shows for a moment. An Ask card stays for
// the next instruction, and so does a card while a session runs.
func (a *app) copyAnswer() {
	a.closeLangMenu()
	if !a.answer.open || a.answer.text == "" {
		return
	}
	a.markCopied()
	if a.answer.kind == store.KindRewrite || a.sess.State.Live() || a.bgID != "" && a.bgSess.State.Live() {
		return
	}
	a.closeAnswer()
	a.showNotice(sessionNotice{text: i18n.T("Copied"), ok: true, over: a.answer.open})
}

// markCopied copies the card's text and marks its Copy for a moment.
func (a *app) markCopied() {
	a.copyOverlayText(a.answer.text)
	a.setDelivery(a.answer.id, "copy", proto.App{})
	a.answer.copySeq++
	sequence, id := a.answer.copySeq, a.answer.id
	a.answer.copied = true
	a.later(copyMark, func() {
		if a.answer.open && a.answer.copySeq == sequence && a.answer.id == id {
			a.answer.copied = false
			if a.ov.win != nil {
				a.ov.win.Invalidate()
			}
		}
	})
}

func (a *app) toggleQuote(turn int) {
	if a.answer.ui.quotesOpen == nil {
		a.answer.ui.quotesOpen = map[int]bool{}
	}
	a.answer.ui.quotesOpen[turn] = !a.answer.ui.quotesOpen[turn]
	a.ov.projection.cardReady = false
	a.overlaySync()
}

// cardHovered binds the card's letter keys while the pointer is over the
// card and unbinds them when it leaves (wall 146: bound whenever the card
// showed, c and r could not be typed in other apps).
func (a *app) cardHovered(on bool) {
	// A card that shows or grows under a pointer that stays still gets no
	// pointer event, and c did nothing until the pointer moved: ask where
	// the pointer is. Nor does the pointer leaving it then, so look again
	// until the pointer is off the card.
	if !on && a.pointerOnCard() {
		on = true
		a.watchCardPointer()
	}
	if on == a.ov.cardHover {
		return
	}
	a.ov.cardHover = on
	a.post(a.syncHotkeys)
}

// cardPointerPoll is how often a card bound under a still pointer looks
// where the pointer is.
const cardPointerPoll = 250 * time.Millisecond

func (a *app) watchCardPointer() {
	if a.ov.pointerWatch {
		return
	}
	a.ov.pointerWatch = true
	a.later(cardPointerPoll, func() {
		a.ov.pointerWatch = false
		if a.ov.cardHover {
			a.cardHovered(false)
		}
	})
}

// pointerOnCard says the pointer is on the shown card's face (the window
// less its margin), and the card is the window there: another app's window
// over the card takes the pointer, as it takes hover.
func (a *app) pointerOnCard() bool {
	if !a.overlayNative() || !a.ov.shown || a.ov.mode != ovAnswer {
		return false
	}
	scale := a.prefs.Appearance.Scale
	p, f := overlayCursor(), scaledCardFrame(a.ov.frame, scale)
	pad := scaledCardFrame(mygo.Rectangle{Width: layout.Pad, Height: layout.Pad}, scale)
	return p.X >= f.X+pad.Width && p.X < f.X+f.Width-pad.Width && p.Y >= f.Y+pad.Height && p.Y < f.Y+f.Height-pad.Height && cardOnTop(a, p)
}

// cardOnTop says the card's window is the frontmost one at p.
var cardOnTop = func(a *app, p mygo.Point) bool {
	return a.ov.win != nil && macx.WindowAt(p.X, p.Y) == macx.WindowNumber(a.ov.win.NativeHandle())
}
