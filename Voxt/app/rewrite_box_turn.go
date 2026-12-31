package main

// A turn of the Rewrite card that was sent: what it took from the composer,
// and how that comes back when it gets no answer.

import (
	"cmp"
	"slices"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
)

// boxPictures are the pictures of one turn, with what the composer shows of them.
type boxPictures struct {
	images [][]byte
	thumbs []*boxBitmap
	info   []boxImageInfo
}

func (p *boxPictures) remove(i int) {
	p.images = slices.Delete(p.images, i, i+1)
	if i < len(p.thumbs) {
		p.thumbs = slices.Delete(p.thumbs, i, i+1)
	}
	if i < len(p.info) {
		p.info = slices.Delete(p.info, i, i+1)
	}
}

// boxTurn is a sent turn as its composer held it: from then on the composer
// holds the next one. It ends in one of two ways, both whole: it comes back
// (boxRestoreTurn, boxTakeBack), or it goes with its answer (boxKeep, dropBox).
type boxTurn struct {
	said     string // what waited in the voice preview; what the session heard, once it ends
	text     string
	segments []boxTextSegment
	pictures boxPictures
	// own: the request was made from it and typed goes beside the
	// instruction; else what was said is the session's to tell, and the
	// session read the rest from boxShare.
	own   bool
	typed string
}

func joinLines(parts ...string) string {
	parts = slices.DeleteFunc(parts, func(s string) bool { return strings.TrimSpace(s) == "" })
	return strings.Join(parts, "\n")
}

func (b *rewriteBox) pictures() boxPictures { return boxPictures{b.images, b.thumbs, b.imageInfo} }

func (b *rewriteBox) setPictures(p boxPictures) {
	b.images, b.thumbs, b.imageInfo = p.images, p.thumbs, p.info
}

// turn is what is being answered: the sent turn, or what the composer holds
// until its session is seen to write (sessionChanged).
func (b *rewriteBox) turn() boxTurn {
	if b.sent != nil {
		return *b.sent
	}
	return boxTurn{text: b.text, segments: b.textSegments, pictures: b.pictures()}
}

// boxTakeTurn makes what the composer holds the sent turn.
func (a *app) boxTakeTurn() *boxTurn {
	b, turn := &a.box, a.box.turn()
	b.sent, b.text, b.textSegments, b.textSegmentsDirty = &turn, "", nil, true
	b.setPictures(boxPictures{})
	return b.sent
}

// boxTakeInput makes what the composer holds the sent turn of a request made
// here. Its words are the instruction, which the card shows, and its files go
// beside them.
func (a *app) boxTakeInput() (words string) {
	turn := a.boxTakeTurn()
	turn.own = true
	var files, rest []boxTextSegment
	for _, s := range turn.segments {
		if s.File {
			files = append(files, s)
		} else {
			rest = append(rest, s)
		}
	}
	words, turn.typed = strings.TrimSpace(boxContent(rest, turn.text)), boxContent(files, "")
	if words == "" {
		words, turn.typed = strings.TrimSpace(turn.typed), ""
	}
	a.box.ui.text = "" // the view being drawn stores it again
	return words
}

// boxStoreShare is what the session reads (boxShare): the turn it answers,
// never the next one's input.
func (a *app) boxStoreShare() {
	text, turn := a.boxTextContent(), a.box.sent
	if turn == nil {
		a.boxShare.store(text, a.box.images)
		return
	}
	if text = ""; !turn.own {
		text = boxContent(turn.segments, turn.text)
	}
	a.boxShare.store(text, turn.pictures.images)
}

// boxPutBack puts the sent turn's text, files and pictures in front of the
// composer's.
func (a *app) boxPutBack() {
	b, turn := &a.box, a.box.sent
	b.sent = nil
	segments := slices.Clone(turn.segments)
	switch {
	case turn.text == "":
	case len(b.textSegments) == 0:
		b.text = joinLines(turn.text, b.text)
	case b.textSegments[0].Pasted:
		segments = append(segments, a.newBoxTextSegment(turn.text, "", false))
	default:
		segments = append(segments, a.newBoxTextSegment(turn.text+"\n", "", false))
	}
	b.textSegments, b.textSegmentsDirty = append(segments, b.textSegments...), true
	p := turn.pictures
	b.setPictures(boxPictures{slices.Concat(p.images, b.images), slices.Concat(p.thumbs, b.thumbs), slices.Concat(p.info, b.imageInfo)})
}

// boxEndedTurn is the turn that the ended session s worked on, with what was
// said for it: the recording's, whose end can come before it is seen to write.
func (a *app) boxEndedTurn(s session.Snapshot) *boxTurn {
	turn := a.box.sent
	if turn == nil {
		turn = a.boxTakeTurn()
		if strings.HasPrefix(s.Raw, a.box.held) {
			a.box.held = "" // Raw has it too (StartRequest.Said)
		}
	}
	if !turn.own {
		turn.said, turn.typed = cmp.Or(s.Spoken, s.Raw, a.box.instruction), boxContent(turn.segments, turn.text)
		if strings.TrimSpace(turn.said) == strings.TrimSpace(turn.typed) {
			turn.said = "" // nothing was said: the typed text was the instruction
		}
	}
	return turn
}

// boxRestoreTurn puts a turn that got no answer back in front of what was
// added since.
func (a *app) boxRestoreTurn() {
	a.box.instruction = a.box.sent.said
	a.boxPutBack()
	if a.box.held != "" {
		a.boxKeptSpeech()
	}
	a.boxSync()
}

// boxTakeBack is boxRestoreTurn for a turn whose session is cancelled as its
// card goes: its end comes when the card is gone. An answer that has words
// already takes its turn along.
func (a *app) boxTakeBack() {
	s, id := a.cardSnapshot(), a.boxSessionID()
	if s.ID != id {
		s = session.Snapshot{} // it has just been asked
	}
	if a.box.sent == nil && a.box.sending == "" || s.CanStop() {
		return
	}
	a.box.session, a.box.sending = "", ""
	a.boxEndedTurn(s)
	a.boxRestoreTurn()
}

// boxKeptSpeech is what was said and waits to be sent, with what a send that
// failed asked for in front.
func (a *app) boxKeptSpeech() string {
	if a.boxSessionID() == "" {
		a.box.held, a.box.instruction = joinLines(a.box.instruction, a.box.held), ""
	}
	return a.box.held
}

// boxJoinNext makes one request of a turn withdrawn before its answer had a
// word and of what waits for the next: both instructions, and what went
// beside either.
func (a *app) boxJoinNext(asked string) {
	turn := a.box.sent
	a.box.sent = nil
	words := a.boxTakeInput()
	typed := joinLines(turn.typed, a.box.sent.typed)
	if !turn.own && turn.said == "" {
		typed = a.box.sent.typed // what was typed is what it asked
	}
	a.boxPutBack()
	a.box.sent = turn
	a.boxPutBack()
	joined := a.boxTakeTurn()
	joined.said, joined.own, joined.typed = joinLines(turn.said, a.box.held), true, typed
	a.box.instruction, a.box.held = joinLines(asked, words, a.box.held), ""
	a.boxStoreShare()
}

// sentFiles are the files of the turn being answered.
func (b *rewriteBox) sentFiles() []boxTextSegment {
	return slices.DeleteFunc(slices.Clone(b.turn().segments), func(s boxTextSegment) bool { return !s.File })
}
