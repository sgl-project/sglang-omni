package main

// The next instruction, typed or spoken while the Rewrite card's answer is
// still being written.

import (
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// boxPictures are the pictures of one turn, with what the composer shows of them.
type boxPictures struct {
	images [][]byte
	thumbs []*boxBitmap
	info   []boxImageInfo
}

// boxTurnSent says whether box.images went with a turn that is not answered
// yet: they stay that turn's, and new pictures go into box.next.
func (a *app) boxTurnSent() bool {
	return a.boxSent() || a.box.typedFollowUp && a.boxSessionID() != ""
}

func (a *app) boxImageCount() int {
	if a.boxTurnSent() {
		return len(a.box.next.images)
	}
	return len(a.box.images)
}

func (a *app) boxEditPictures(edit func(*boxPictures)) {
	if a.boxTurnSent() {
		edit(&a.box.next)
		return
	}
	p := boxPictures{a.box.images, a.box.thumbs, a.box.imageInfo}
	edit(&p)
	a.box.images, a.box.thumbs, a.box.imageInfo = p.images, p.thumbs, p.info
}

// boxTakeNextPictures puts the next turn's pictures after those of a turn
// that got no answer, as many as one turn holds.
func (a *app) boxTakeNextPictures() {
	b, n := &a.box, a.box.next
	take := min(len(n.images), max(0, boxMaxImages-len(b.images)))
	b.limit = b.limit || take < len(n.images)
	b.images = append(b.images, n.images[:take]...)
	b.thumbs = append(b.thumbs, n.thumbs[:take]...)
	b.imageInfo = append(b.imageInfo, n.info[:take]...)
	b.next = boxPictures{}
}

// boxMicOff ends the card's recording and sends nothing: what was said stays
// in the voice preview.
func (a *app) boxMicOff() {
	if a.sess.ID != "" && (a.sess.ID == a.box.session || a.sess.ID == a.boxDictationID) {
		a.stopSession()
	}
}

// boxCanInterrupt says whether text or a picture for the next turn waits while the
// answer to the last one is written.
func (a *app) boxCanInterrupt() bool {
	return a.boxSent() && !a.box.interrupting &&
		(a.box.typedFollowUp && a.boxNextInstruction() != "" || len(a.box.next.images) > 0)
}

// boxInterrupt sends the text typed while an answer is written: the answer
// stops, and boxInterrupted sends the text once it has ended.
func (a *app) boxInterrupt() bool {
	if !a.boxCanInterrupt() {
		return false
	}
	a.box.interrupting = true
	a.boxStop()
	return true
}

// boxAskNext is the Rewrite shortcut, in any app, while the card's answer is
// written: it records the next instruction and the answer goes on. Pressed again,
// the recording ends (boxAskHeard).
func (a *app) boxAskNext(target proto.App, hold string) bool {
	if !a.boxSent() || a.sess.ID == a.boxDictationID {
		return false
	}
	id, _ := a.startSessionID(session.StartRequest{Kind: store.KindTranscribe, Target: target, HoldBinding: hold, Composer: true})
	if a.boxDictationAsk = id != "" && id == a.boxDictationID; a.boxDictationAsk {
		a.box.raise = true
		a.boxSync()
	}
	return true
}

// boxAskHeard takes what was said for the next turn. It stays in the voice
// preview until the user sends it, or has already: then what is typed goes
// also when nothing was heard.
func (a *app) boxAskHeard(said string, send bool) {
	if said != "" {
		a.beginNextBoxInput()
		a.box.held = strings.TrimSpace(a.box.held + "\n" + said)
		a.boxSync()
	}
	if !send {
		return
	}
	gen := a.boxGen
	a.post(func() { // the dictation's end is dealt with first
		if a.box.open && a.boxGen == gen {
			a.boxSend()
		}
	})
}

// boxNextInstruction is what the next turn asks: the typed text, then what
// was said.
func (a *app) boxNextInstruction() string {
	return strings.TrimSpace(strings.TrimRight(a.boxTextContent(), " \n") + "\n" + a.box.held)
}

// boxInterrupted sends the waiting text after its answer ended. What was
// written stays as a turn; with nothing written yet (unanswered), the new
// text joins the instruction that got no answer.
func (a *app) boxInterrupted(unanswered bool) {
	if unanswered {
		a.box.instruction = strings.TrimSpace(a.box.instruction + "\n" + a.boxNextInstruction())
		a.box.text, a.box.textSegments, a.box.textSegmentsDirty = a.box.sentText, nil, true
		a.box.sentText, a.box.held = "", ""
		a.boxShare.store(a.boxTextContent(), a.box.images)
	}
	gen := a.boxGen
	a.post(func() { // the session's end is dealt with first
		if a.box.open && a.boxGen == gen {
			a.boxSend()
		}
	})
}
