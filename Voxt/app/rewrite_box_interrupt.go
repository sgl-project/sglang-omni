package main

// The next instruction, typed or spoken while the Rewrite card's answer is
// still being written.

import (
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/imgconv"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// boxWhole is the picture that is previewed, decoded only while it shows: a
// photo takes 50 MB.
func (a *app) boxWhole() *boxBitmap {
	b, images := &a.box, a.box.images
	i := b.ui.previewImage - 1
	if i < 0 || i >= len(images) || len(images[i]) == 0 {
		b.whole, b.wholeOf = nil, nil
		return nil
	}
	data := images[i]
	if of := &data[0]; b.wholeOf != of {
		b.whole, b.wholeOf = nil, of
		a.async(func() {
			whole, err := imgconv.Whole(data)
			if err != nil {
				return
			}
			bitmap := newBoxBitmap(whole)
			a.post(func() {
				if a.box.wholeOf == of {
					a.box.whole = bitmap
					a.boxSync()
				}
			})
		})
	}
	return b.whole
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
		(a.boxNextInstruction() != "" || len(a.box.images) > 0)
}

// boxInterrupt sends the text typed while an answer is written: the answer
// stops, and boxEnded sends the text once it has: what was written stays as a
// turn, and one without a word yet is asked again with it (boxJoinNext).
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
		a.box.held = strings.TrimSpace(a.box.held + "\n" + said)
		a.boxKeptSpeech() // after the turn's that came back meanwhile
		a.boxSync()
	}
	if !send {
		return
	}
	a.boxSendLater()
}

// boxNextInstruction is what the next turn asks: the typed text, then what
// was said.
func (a *app) boxNextInstruction() string {
	return strings.TrimSpace(strings.TrimRight(a.boxTextContent(), " \n") + "\n" + a.box.held)
}

// boxSendLater sends what waits once the session's end is dealt with.
func (a *app) boxSendLater() {
	gen := a.boxGen
	a.post(func() {
		if a.box.open && a.boxGen == gen {
			a.boxSend()
		}
	})
}
