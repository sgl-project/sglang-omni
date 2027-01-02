package main

import (
	"fmt"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/helpertest"
)

// boxHolds is what the composer holds to send: its text, files and pictures,
// and what was said.
func boxHolds(a *app) string {
	return fmt.Sprintf("%s | %s | %s", a.boxTextContent(), boxAdds(a), joinLines(a.box.instruction, a.box.held))
}

// sentText is all the text of a request, and how many pictures it had.
func sentText(sent []string) string {
	pictures := 0
	text := ""
	for _, part := range sent {
		if strings.Contains(part, "<") {
			text += part
		} else {
			pictures++
		}
	}
	return fmt.Sprintf("%s\n%d pictures", text, pictures)
}

// A turn that gets no answer comes back whole, in front of what was added
// after it was sent: the speech, the text, the files as their cards with their
// pages, the pictures. Then both go in one request. The same for a refusal, the stop
// square, and an interrupt whose joined request fails.
func TestBoxTurnComesBackWhole(t *testing.T) {
	front := helpertest.Apps["com.tinyspeck.slackmacgap"]
	for _, tc := range []struct {
		end    string
		spoken bool
	}{{"refused", true}, {"refused", false}, {"stopped", true}, {"stopped", false}, {"interrupted", true}, {"interrupted", false}} {
		t.Run(fmt.Sprintf("%s spoken-%t", tc.end, tc.spoken), func(t *testing.T) {
			stubBoxPDF(t, "report", 2, 12)
			a, tr, server := boxServerApp(t, "")
			said := ""
			if tc.spoken {
				said = "make it formal"
			}
			startSaying(a, tr, "rewrite/0", front, said)
			if !tc.spoken {
				tap(a, "rewrite/0", front)
				a.pump("a card that waits for typing", func() bool { return a.box.quiet && a.boxIdle() })
			}
			a.boxAddFiles(boxTestFiles(t, "a.png", "b.pdf"), false)
			a.pump("the files", func() bool { return a.boxPending == 0 && len(a.box.images) == 3 })
			a.typeNextInCard("first text")
			server.hold = make(chan struct{})
			a.boxSendNow()
			waitFor(t, func() { a.drain(10 * time.Millisecond) }, func() bool { return a.boxSent() && len(server.requests()) == 1 })

			a.typeNextInCard("second text")
			a.boxAddFiles(boxTestFiles(t, "c.png", "d.md"), false)
			a.pump("the next files", func() bool { return a.boxPending == 0 && len(a.box.images) == 1 })
			switch tc.end {
			case "refused":
				server.set(500, "down")
				close(server.hold)
			case "stopped":
				a.boxStop()
			case "interrupted":
				server.set(500, "down")
				a.boxSendNow()
				waitFor(t, func() { a.drain(10 * time.Millisecond) }, func() bool { return len(server.requests()) == 2 })
				if got := sentText(server.requests()[1]); !strings.Contains(got, "4 pictures") || strings.Count(got, "text of d.md") != 1 || strings.Count(got, "File: b.pdf\nreport") != 1 || !strings.Contains(got, "first text") || !strings.Contains(got, "second text") {
					t.Errorf("the joined request: %s", got)
				}
				close(server.hold)
			}
			a.pump("the turn back", func() bool { return a.box.shown && !a.sess.State.Live() && a.box.sending == "" && a.box.session == "" })
			for _, want := range []string{"File: b.pdf\nreport\n", "first text", "File: d.md\ntext of d.md\n", "second text"} {
				if strings.Count(a.boxTextContent(), want) != 1 {
					t.Errorf("the card does not hold %q once: %s", want, boxHolds(a.app))
				}
			}
			if at := strings.Index(a.boxTextContent(), "first text"); at > strings.Index(a.boxTextContent(), "second text") {
				t.Errorf("out of order: %s", boxHolds(a.app))
			}
			if a.box.instruction != said || len(a.box.images) != 4 || a.box.sent != nil {
				t.Errorf("speech %q, %d pictures", a.box.instruction, len(a.box.images))
			}
			tt := hudTester(a.boxView, boxWinW, boxWinH)
			fitBox(a.app, tt)
			for _, card := range []string{"Preview b.pdf", "Preview d.md", "Preview a.png", "Preview c.png"} {
				if !has(tt, card) {
					t.Errorf("no %q in %q", card, tt.AccessLabels())
				}
			}
			if v := a.boxViewState(); v.ImageInfo[1].File == 0 {
				t.Error("a page left its file's card")
			}

			server.set(0, "")
			server.hold = nil
			before := len(server.requests())
			a.boxSendNow()
			a.pump("the answer", func() bool { return a.answer.open && !a.sess.State.Live() })
			got := sentText(server.requests()[before])
			for _, want := range []string{said, "first text", "second text", "File: b.pdf\nreport", "text of d.md", "4 pictures"} {
				if !strings.Contains(got, want) {
					t.Errorf("sent again without %q: %s", want, got)
				}
			}
			if a.boxTextContent() != "" || len(a.box.images) != 0 {
				t.Errorf("after the answer: %s", boxHolds(a.app))
			}
		})
	}
}

// B5 after E5: the shortcut after a failed send adds to the speech that was
// kept.
func TestBoxShortcutAfterAFailedSendAddsSpeech(t *testing.T) {
	a, tr, server := boxServerApp(t, "")
	front := helpertest.Apps["com.tinyspeck.slackmacgap"]
	startSaying(a, tr, "rewrite/0", front, "make it formal")
	server.set(500, "down")
	a.boxSendNow()
	a.pump("the failure", func() bool { return a.box.failed && !a.sess.State.Live() })
	startSaying(a, tr, "rewrite/0", front, "and short")
	tt := hudTester(a.boxView, boxWinW, boxWinH)
	fitBox(a.app, tt)
	if v := a.boxViewState(); !strings.HasPrefix(v.VoiceLine, "make it formal") || a.box.failed || has(tt, "Try again") {
		t.Fatalf("while speaking again: %q, failed %v", v.VoiceLine, a.box.failed)
	}
	tap(a, "rewrite/0", front)
	a.pump("both kept", func() bool { return !a.sess.State.Live() && a.box.held != "" })
	server.set(0, "")
	a.boxSendNow()
	a.pump("the answer", func() bool { return a.answer.open && !a.sess.State.Live() })
	sent := server.requests()
	if got := sentText(sent[len(sent)-1]); !strings.Contains(got, "make it formal\nand short") {
		t.Errorf("sent %s", got)
	}
}

// A sent turn shows its words in the bubble and its files as cards, never
// their text, while the answer is written, after it, and in the turns before.
func TestBoxSentTurnShowsFilesAsCards(t *testing.T) {
	front := helpertest.Apps["com.tinyspeck.slackmacgap"]
	for _, words := range []string{"sum it up", ""} {
		t.Run("words-"+words, func(t *testing.T) {
			stubBoxPDF(t, "line one\nline two\n", 2, 12)
			a, tr, server := boxServerApp(t, "")
			startSaying(a, tr, "rewrite/0", front, "")
			tap(a, "rewrite/0", front)
			a.pump("a card that waits for typing", func() bool { return a.box.quiet && a.boxIdle() })
			a.boxAddFiles(boxTestFiles(t, "a.png", "b.pdf", "c.md"), false)
			a.pump("the files", func() bool { return a.boxPending == 0 && len(a.box.images) == 3 })
			a.typeNextInCard(words)
			server.hold = make(chan struct{})
			a.boxSendNow()
			waitFor(t, func() { a.drain(10 * time.Millisecond) }, func() bool { return a.boxSent() && len(server.requests()) == 1 })
			if got := sentText(server.requests()[0]); !strings.Contains(got, "File: b.pdf\nline one\nline two\nFile: c.md\ntext of c.md") || !strings.Contains(got, "3 pictures") {
				t.Errorf("sent %s", got)
			}
			shows := func(when string) {
				t.Helper()
				tt := hudTester(a.boxView, boxWinW, 900)
				a.box.area = ovTestArea
				frames(tt)
				texts := tt.Texts()
				for _, name := range []string{"b.pdf", "PDF, 12 pages", "c.md"} {
					if count := len(slices.DeleteFunc(slices.Clone(texts), func(s string) bool { return s != name })); count != 1 {
						t.Errorf("%s: %q shows %d times in %q", when, name, count, texts)
					}
				}
				if slices.ContainsFunc(texts, func(s string) bool {
					return strings.Contains(s, "line one") || strings.Contains(s, "text of") || s == "…"
				}) {
					t.Errorf("%s: the file's text shows: %q", when, texts)
				}
				if words != "" {
					bubble, card := boxFind(t, tt, words), boxFind(t, tt, "PDF, 12 pages")
					if !hasExact(tt, words) || card.Y+card.H > bubble.Y {
						t.Errorf("%s: the card %+v is not over the bubble %+v", when, card, bubble)
					}
				}
				var pictures int
				for _, preview := range a.ov.ui.cardPreviews {
					if preview.Image != nil {
						pictures++
					}
				}
				if pictures != 1 {
					t.Errorf("%s: %d pictures over the bubble, want a.png alone", when, pictures)
				}
			}
			shows("while the answer is written")
			close(server.hold)
			a.pump("the answer", func() bool { return a.answer.open && !a.sess.State.Live() })
			shows("answered")
			server.hold = nil
			a.typeNextInCard("shorter")
			a.boxSendNow()
			a.pump("the second answer", func() bool { return len(a.answer.turns) == 2 && !a.sess.State.Live() })
			shows("after a follow-up")
		})
	}
}

// A picture added to a follow-up goes after those of the turns before, and
// the next follow-up takes them all.
func TestBoxFollowUpKeepsTheEarlierPictures(t *testing.T) {
	a, tr, server := boxServerApp(t, "")
	front := helpertest.Apps["com.tinyspeck.slackmacgap"]
	startSaying(a, tr, "rewrite/0", front, "what is it")
	a.boxAttach(boxJPEGOf(t, 20, 10), "one")
	a.boxSendNow()
	a.pump("the first answer", func() bool { return a.answer.open && !a.sess.State.Live() })
	a.boxAttach(boxJPEGOf(t, 30, 10), "two")
	for turn, words := range []string{"compare it with the first", "in one line"} {
		a.typeNextInCard(words)
		a.boxSendNow()
		a.pump("the next answer", func() bool { return len(a.answer.turns) == turn+2 && !a.sess.State.Live() })
	}
	sent := server.requests()
	var pictures [][]string
	for _, request := range sent {
		pictures = append(pictures, slices.DeleteFunc(slices.Clone(request), func(s string) bool { return strings.Contains(s, "<") }))
	}
	if len(sent) != 3 || len(pictures[0]) != 1 || len(pictures[1]) != 2 || pictures[1][0] != pictures[0][0] || !slices.Equal(pictures[1], pictures[2]) {
		t.Errorf("the requests have %d, %d and %d pictures", len(pictures[0]), len(pictures[1]), len(pictures[2]))
	}
}
