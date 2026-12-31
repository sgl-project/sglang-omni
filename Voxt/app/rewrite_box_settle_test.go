package main

import (
	"fmt"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/helpertest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// settleInput is one turn's input; what is left out is not in it.
type settleInput struct {
	speech, text, picture, file string
}

// settleDraft is what the turns are in a card that opens again: what was said
// is text there, which the user can edit, after what was typed.
func settleDraft(turns []settleInput) []settleInput {
	var said []settleInput
	turns = slices.Clone(turns)
	for i, in := range turns {
		said = append(said, settleInput{text: in.speech})
		turns[i].speech = ""
	}
	return append(turns, said...)
}

// settleWhole says what is wrong when text, speech and pictures are not all of
// the turns, each thing once and in order. A PDF has two scanned pages.
func settleWhole(text, speech string, pictures []string, turns ...settleInput) string {
	var wantText, wantSpeech, wantPictures []string
	for _, in := range turns {
		if in.picture != "" {
			wantPictures = append(wantPictures, in.picture)
		}
		if in.file != "" {
			wantText = append(wantText, "File: "+in.file, "report")
			wantPictures = append(wantPictures, in.file, in.file)
		}
		if in.text != "" {
			wantText = append(wantText, in.text)
		}
		if in.speech != "" {
			wantSpeech = append(wantSpeech, in.speech)
		}
	}
	lines := strings.FieldsFunc(text, func(r rune) bool { return r == '\n' })
	if !slices.Equal(lines, wantText) || speech != strings.Join(wantSpeech, "\n") || !slices.Equal(pictures, wantPictures) {
		return fmt.Sprintf("%q, speech %q, pictures %q;\nwant %q, %q, %q", lines, speech, pictures, wantText, wantSpeech, wantPictures)
	}
	return ""
}

func settleComposer(a *app, turns ...settleInput) string {
	var pictures []string
	for _, info := range a.box.imageInfo {
		pictures = append(pictures, info.Source)
	}
	if len(a.box.images) != len(pictures) || len(a.box.thumbs) != len(pictures) || a.box.sent != nil {
		return fmt.Sprintf("%d pictures, %d thumbnails, %d names, a turn still sent: %v", len(a.box.images), len(a.box.thumbs), len(pictures), a.box.sent != nil)
	}
	return settleWhole(a.boxTextContent(), joinLines(a.box.instruction, a.box.held), pictures, turns...)
}

// Every way a turn or its card ends, with every kind of input in it and in the
// turn after it: it comes back whole, in front of the next, or goes whole. Sent
// again, all of it goes in one request, once. The ways of unsent end a card
// with an answer, or a recording for it, before the user sends.
func TestBoxEveryEndingSettlesTheTurn(t *testing.T) {
	const pdf = 2
	stubBoxPDF(t, "report", pdf, 12)
	slack, self := helpertest.Apps["com.tinyspeck.slackmacgap"], proto.App{BundleID: selfBundleID, Name: "Voxt"}
	firsts := []settleInput{
		{text: "first text"},
		{speech: "first words"},
		{text: "first text", picture: "a.png", file: "b.pdf"},
		{speech: "first words", text: "first text", picture: "a.png", file: "b.pdf"},
	}
	nexts := []settleInput{
		{},
		{text: "next text"},
		{speech: "next words"},
		{picture: "c.png", file: "d.pdf"},
		{speech: "next words", text: "next text", picture: "c.png", file: "d.pdf"},
	}
	unsent := []string{"nothing heard", "cancelled recording", "inserted", "escaped"}
	for _, end := range append([]string{"done", "failed", "stopped", "cancelled", "closed", "said more", "interrupted", "cancelled follow-up", "closed follow-up"}, unsent...) {
		for i, first := range firsts {
			for j, next := range nexts {
				switch {
				case end == "interrupted" && next == settleInput{}:
					continue // Send has nothing to interrupt with
				case slices.Contains(unsent, end) && j > 1:
					continue // one turn, added before the recording (0) or while it runs (1)
				case end == "closed" && next.speech != "":
					continue // TestBoxClosedBesideSpeechGoesOn: the answer is still written
				}
				t.Run(fmt.Sprint(end, " ", i, " ", j), func(t *testing.T) {
					a, tr, server := boxServerApp(t, "")
					wait := func(cond func() bool) {
						t.Helper()
						waitFor(t, func() { a.drain(5 * time.Millisecond) }, cond)
					}
					add := func(in settleInput) {
						t.Helper()
						var names []string
						for _, name := range []string{in.picture, in.file} {
							if name != "" {
								names = append(names, name)
							}
						}
						if len(names) > 0 {
							a.boxAddFiles(boxTestFiles(t, names...), false)
							wait(func() bool { return a.boxPending == 0 })
						}
						if in.text != "" {
							a.typeNextInCard(in.text)
						}
					}
					before := slices.Contains(unsent, end)
					follow := before || strings.HasSuffix(end, "follow-up")
					if follow || first.speech == "" {
						startSaying(a, tr, "rewrite/0", slack, "")
						tap(a, "rewrite/0", slack)
						wait(func() bool { return a.box.quiet && a.boxIdle() })
					}
					if follow {
						a.typeNextInCard("before")
						a.boxSendNow()
						wait(func() bool { return a.answer.open && !a.sess.State.Live() })
					}
					if first.speech != "" {
						startSaying(a, tr, "rewrite/0", slack, first.speech)
					}
					late := before && j == 1
					if late {
						next = settleInput{}
					} else {
						add(first)
					}
					if !before {
						server.hold = make(chan struct{})
						asked := len(server.requests()) + 1
						a.boxSendNow()
						wait(func() bool { return a.boxSent() && len(server.requests()) == asked })
					} else if first.speech != "" {
						tap(a, "rewrite/0", slack)
						wait(func() bool { return a.box.held != "" && !a.sess.State.Live() })
					}

					if next.speech != "" {
						a.box.ui.editorActive, a.box.ui.editorID = true, -1
						startSaying(a, tr, "rewrite/0", self, next.speech)
						tap(a, "rewrite/0", self)
						wait(func() bool { return a.box.held != "" })
					}
					switch end {
					case "nothing heard":
						startSaying(a, tr, "rewrite/0", slack, "")
					case "cancelled recording":
						startSaying(a, tr, "rewrite/0", slack, "never mind")
					}
					if late {
						add(first)
					}
					add(next)

					ended := func() bool { return a.boxSessionID() == "" && !a.sess.State.Live() && a.bgID == "" }
					kept := []settleInput{first, next}
					more := settleInput{speech: "and more", picture: "e.png"}
					switch end {
					case "done":
						close(server.hold)
						kept = []settleInput{next}
					case "failed":
						server.set(500, "down")
						close(server.hold)
					case "stopped", "said more":
						a.boxStop()
					case "interrupted":
						server.set(500, "down")
						a.boxSendNow()
						wait(func() bool { return len(server.requests()) == 2 })
						close(server.hold)
					case "closed", "closed follow-up":
						a.boxCloseCard()
					case "nothing heard":
						tap(a, "rewrite/0", slack)
					case "inserted":
						a.insertAnswer()
						wait(func() bool { return !a.answer.open })
					default:
						a.hotkeyFired(proto.HotkeyEventParams{Binding: "cancel", Phase: proto.PhaseTrigger, Front: &slack})
						if end == "cancelled follow-up" && next.speech == "" {
							kept = []settleInput{next} // the answer stays, what it was asked for goes
						}
					}
					wait(ended)
					server.set(0, "")
					server.hold = nil
					closes := end == "cancelled" && next.speech == "" || strings.HasPrefix(end, "closed") || end == "inserted" || end == "escaped"
					if a.box.open == closes || a.answer.open != (!closes && follow || end == "done") {
						t.Fatalf("the card is open: %v, with an answer: %v", a.box.open, a.answer.open)
					}
					if closes {
						kept = settleDraft(kept)
						a.boxIn(slack)
					}
					if wrong := settleComposer(a.app, kept...); wrong != "" {
						t.Fatal(wrong)
					}
					if end == "said more" {
						startSaying(a, tr, "rewrite/0", slack, more.speech)
						add(settleInput{picture: more.picture})
						if n := len(a.boxViewState().Thumbnails); n != len(a.box.images) || a.boxShareOf(t) != n {
							t.Fatalf("while speaking: %d thumbnails, %d pictures, %d to send", n, len(a.box.images), a.boxShareOf(t))
						}
						tap(a, "rewrite/0", slack)
						wait(ended)
						kept = append(kept, more)
						if wrong := settleComposer(a.app, kept...); wrong != "" {
							t.Fatal(wrong)
						}
					}

					empty := !slices.ContainsFunc(kept, func(in settleInput) bool { return in.speech != "" || in.text != "" || in.file != "" })
					if empty {
						return // nothing to ask
					}
					asked := len(server.requests())
					a.boxSendNow()
					wait(func() bool { return a.answer.open && ended() && len(server.requests()) > asked })
					got := sentText(server.requests()[asked])
					pictures := 0
					if end == "done" { // a follow-up takes the earlier pictures again
						pictures = 3 * strings.Count(first.picture, "a.png")
					}
					for _, in := range kept {
						for _, want := range []string{in.speech, in.text, in.file} {
							if want != "" && strings.Count(got, want) != 1 {
								t.Errorf("%q goes %d times: %s", want, strings.Count(got, want), got)
							}
						}
						if in.picture != "" {
							pictures++
						}
						if in.file != "" {
							pictures += pdf
						}
					}
					if !strings.HasSuffix(got, fmt.Sprintf("\n%d pictures", pictures)) {
						t.Errorf("want %d pictures: %s", pictures, got)
					}
					if wrong := settleComposer(a.app); wrong != "" {
						t.Errorf("after the answer: %s", wrong)
					}
				})
			}
		}
	}
}

// The card closed while the next instruction is said, or was: the first answer
// goes on beside it and still comes, and what was said is the draft.
func TestBoxClosedBesideSpeechGoesOn(t *testing.T) {
	a, tr, server := boxServerApp(t, "")
	startSaying(a, tr, "rewrite/0", helpertest.Apps["com.tinyspeck.slackmacgap"], "first words")
	server.hold = make(chan struct{})
	a.boxSendNow()
	waitFor(t, func() { a.drain(5 * time.Millisecond) }, func() bool { return a.boxSent() && len(server.requests()) == 1 })
	a.box.ui.editorActive, a.box.ui.editorID = true, -1
	self := proto.App{BundleID: selfBundleID, Name: "Voxt"}
	startSaying(a, tr, "rewrite/0", self, "next words")
	tap(a, "rewrite/0", self)
	a.pump("the words", func() bool { return a.box.held == "next words" })
	a.boxCloseCard()
	if a.box.open || a.askDraft.Text != "next words" {
		t.Errorf("open %v, the draft has %q", a.box.open, a.askDraft.Text)
	}
	close(server.hold)
	a.pump("the first answer", func() bool { return a.answer.open && a.bgID == "" })
}

// A turn that comes back while the next one is being said goes in front of it,
// and both go with the next Send.
func TestBoxTurnBackWhileTheNextIsSaid(t *testing.T) {
	for _, stopped := range []bool{false, true} {
		a, tr, server := boxServerApp(t, "")
		startSaying(a, tr, "rewrite/0", helpertest.Apps["com.tinyspeck.slackmacgap"], "first words")
		server.hold = make(chan struct{})
		a.boxSendNow()
		waitFor(t, func() { a.drain(5 * time.Millisecond) }, func() bool { return a.boxSent() && len(server.requests()) == 1 })
		a.box.ui.editorActive, a.box.ui.editorID = true, -1
		self := proto.App{BundleID: selfBundleID, Name: "Voxt"}
		startSaying(a, tr, "rewrite/0", self, "next words")
		if stopped {
			a.boxStop()
		} else {
			server.set(500, "down")
			close(server.hold)
		}
		waitFor(t, func() { a.drain(5 * time.Millisecond) }, func() bool { return a.boxSessionID() == "" && a.bgID == "" })
		server.hold = nil
		server.set(0, "")
		tap(a, "rewrite/0", self)
		a.pump("the words", func() bool { return !a.sess.State.Live() && a.box.held != "" })
		if wrong := settleComposer(a.app, settleInput{speech: "first words"}, settleInput{speech: "next words"}); wrong != "" {
			t.Errorf("stopped %v: %s", stopped, wrong)
		}
		before := len(server.requests())
		a.boxSendNow()
		a.pump("the answer", func() bool { return a.answer.open && !a.sess.State.Live() })
		if got := sentText(server.requests()[before]); !strings.Contains(got, "first words\nnext words") {
			t.Errorf("stopped %v: sent %s", stopped, got)
		}
	}
}

// What was said and waits stays when the next recording is begun with the
// microphone button, in a card with an answer or without.
func TestBoxMicrophoneKeepsWhatWasSaid(t *testing.T) {
	front := helpertest.Apps["com.tinyspeck.slackmacgap"]
	for _, answered := range []bool{false, true} {
		a, tr, _ := boxServerApp(t, "")
		if answered {
			startSaying(a, tr, "rewrite/0", front, "question")
			a.boxSendNow()
			a.pump("the answer", func() bool { return a.answer.open && !a.sess.State.Live() })
		}
		startSaying(a, tr, "rewrite/0", front, "first words")
		tap(a, "rewrite/0", front)
		a.pump("the words", func() bool { return a.box.held == "first words" && !a.sess.State.Live() })
		tr.mu.Lock()
		tr.text = "and more"
		tr.mu.Unlock()
		a.boxSpeak()
		a.pump("the recording", func() bool { return a.sess.State == session.Recording })
		a.speak()
		a.boxMicOff()
		a.pump("the end", func() bool { return !a.sess.State.Live() })
		if a.box.held != "first words\nand more" {
			t.Errorf("answered %v: kept %q", answered, a.box.held)
		}
	}
}

// A Send that waits for a file does not end, nor send, what the user begins to
// say meanwhile: all of it goes with the next Send.
func TestBoxWaitingSendLeavesTheRecording(t *testing.T) {
	a, tr, server := boxServerApp(t, "")
	front := helpertest.Apps["com.tinyspeck.slackmacgap"]
	startSaying(a, tr, "rewrite/0", front, "")
	tap(a, "rewrite/0", front)
	a.pump("a card that waits for typing", func() bool { return a.box.quiet && a.boxIdle() })
	a.typeNextInCard("question")
	seq := a.boxReserve()
	a.boxSendNow()
	startSaying(a, tr, "rewrite/0", front, "half a sentence")
	a.boxConvertedLanding(a.boxGen, seq, boxLanding{})
	a.drain(200 * time.Millisecond)
	if a.sess.State != session.Recording || len(server.requests()) != 0 {
		t.Fatalf("the file ended the recording: %v, %d requests", a.sess.State, len(server.requests()))
	}
	a.boxSendNow()
	a.pump("the answer", func() bool { return a.answer.open && !a.sess.State.Live() })
	if got := sentText(server.requests()[0]); !strings.Contains(got, "question") || !strings.Contains(got, "half a sentence") {
		t.Errorf("sent %s", got)
	}
}

// What waits for the next turn stays when an answer without a card is
// inserted, and a question without its answer when Voxt quits.
func TestBoxDraftWithoutAnAnswer(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.box = rewriteBox{open: true, shown: true, session: "r1", text: "next", sent: &boxTurn{text: "asked"}}
	snap(a, session.Snapshot{ID: "r1", Kind: store.KindRewrite, State: session.Composing})
	snap(a, session.Snapshot{ID: "r1", Kind: store.KindRewrite, State: session.Done, Result: "Shorter.", Inserted: true})
	if a.box.open || a.askDraft.Text != "next" {
		t.Errorf("after inserting: open %v, the draft has %q", a.box.open, a.askDraft.Text)
	}
	a.box = rewriteBox{open: true, shown: true, sending: "r2", text: "next", sent: &boxTurn{text: "asked", own: true}}
	a.boxTakeBack() // as shutdown does
	a.rememberAskDraft()
	if a.askDraft.Text != "asked\nnext" {
		t.Errorf("the draft has %q", a.askDraft.Text)
	}
}

// boxShareOf is how many pictures the session would read.
func (a *sessionApp) boxShareOf(t *testing.T) int {
	_, images, err := a.boxShare.load(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	return len(images)
}

// E3: a file that cannot be read withdraws the send that waited for it, with
// words said or without: the card says so and nothing goes. The next Send
// sends the rest, in the same conversation.
func TestBoxUnreadableFileWithdrawsTheSend(t *testing.T) {
	front := helpertest.Apps["com.tinyspeck.slackmacgap"]
	for _, tc := range []struct {
		name, said string
		answered   bool
		late       bool // the session has the words and waits for the file
	}{
		{"typed", "", false, false},
		{"typed, late", "", false, true},
		{"spoken", "sum it up", false, false},
		{"spoken, late", "sum it up", false, true},
		{"spoken follow-up", "sum it up", true, false},
		{"spoken follow-up, late", "sum it up", true, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			a, tr, server := boxServerApp(t, "")
			if tc.answered {
				startSaying(a, tr, "rewrite/0", front, "first question")
				a.boxSendNow()
				a.pump("the first answer", func() bool { return a.answer.open && !a.sess.State.Live() })
			}
			before := len(server.requests())
			startSaying(a, tr, "rewrite/0", front, tc.said)
			a.typeNextInCard("typed beside")
			path := boxTestFiles(t, "bad.txt")[0]
			if err := os.WriteFile(path, []byte("\xff\xfe\x00bad"), 0o600); err != nil {
				t.Fatal(err)
			}
			card, seq := a.boxAddFileCard("bad.txt", false), a.boxReserve() // read by hand: async is inline here
			if a.boxPending != 1 {
				t.Fatalf("%d waited for", a.boxPending)
			}
			a.boxSendNow()
			if tc.late {
				a.drain(500 * time.Millisecond)
			}
			a.boxConvertedLanding(a.boxGen, seq, boxInput{Path: path, Source: "bad.txt", Card: card}.read(t.Context()))
			a.pump("the end", func() bool { return a.boxPending == 0 && a.boxSessionID() == "" && !a.sess.State.Live() })
			a.drain(100 * time.Millisecond)
			if len(server.requests()) != before || !a.box.open || a.box.err != "This file could not be read: bad.txt" || a.boxTextContent() != "typed beside" || joinLines(a.box.instruction, a.box.held) != tc.said {
				t.Fatalf("%d requests, open %v, says %q, holds %s", len(server.requests())-before, a.box.open, a.box.err, boxHolds(a.app))
			}
			a.boxSendNow()
			a.pump("the answer", func() bool { return a.answer.open && !a.sess.State.Live() && len(server.requests()) == before+1 })
			turns := 1
			if tc.answered {
				turns = 2
			}
			if got := sentText(server.requests()[before]); !strings.Contains(got, "typed beside") || !strings.Contains(got, tc.said) || len(a.answer.turns) != turns || a.sess.State != session.Done {
				t.Errorf("%d turns, sent %s", len(a.answer.turns), got)
			}
		})
	}
}
