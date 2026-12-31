package main

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// streamingBox is a card whose first answer is on its way.
func streamingBox(t *testing.T, chat *fakeChat, words bool) *sessionApp {
	t.Helper()
	a := newBoxApp(t, boxScript(t), chat)
	a.pump("the answer on its way", func() bool { return a.boxSent() && len(chat.requests()) == 1 && a.sess.CanStop() == words })
	return a
}

// TestRewriteInterruptOutlivesAnotherEnd: a session that is not the card's,
// as a dictation, ends between Send and the end of the answer it stops: what
// waits is still sent.
func TestRewriteInterruptOutlivesAnotherEnd(t *testing.T) {
	const long = "A long answer, streamed in many small pieces, one after another."
	for name, chat := range map[string]*fakeChat{
		"being written": {texts: []string{long, "Kurz."}, chunkDelay: 100 * time.Millisecond},
		"no word yet":   {texts: []string{long, "Kurz."}, delay: 2 * time.Second},
	} {
		t.Run(name, func(t *testing.T) {
			a := streamingBox(t, chat, name == "being written")
			a.typeNextInCard("in German, please")
			a.boxSendNow()
			a.sessionEnded(session.Snapshot{ID: "dictation", Kind: store.KindTranscribe, State: session.Cancelled})
			a.pump("the stopped answer's end", func() bool { return a.boxSessionID() == "" || len(chat.requests()) == 2 })
			a.drain(200 * time.Millisecond)
			if n := len(chat.requests()); n != 2 || !strings.Contains(lastUserOf(chat.requests()[n-1]), "in German, please") {
				t.Fatalf("%d requests; the field holds %q, error %q", n, a.boxTextContent(), a.box.err)
			}
		})
	}
}

// TestRewriteDraftKeepsTheNextTurn: a card closed or cancelled while its
// answer is written keeps all that waits for the next turn: the typed text,
// what was said and the pictures, but not the sent ones of a closed card.
func TestRewriteDraftKeepsTheNextTurn(t *testing.T) {
	for _, cancelled := range []bool{false, true} {
		chat := &fakeChat{texts: []string{"Never seen."}, delay: 3 * time.Second}
		a := newBoxApp(t, boxScript(t), chat)
		a.pump("the card", func() bool { return a.box.open && a.sess.State == session.Recording })
		sent, next := boxJPEGOf(t, 8, 8), boxJPEGOf(t, 16, 16)
		a.postQueue(func() { a.boxAttach(sent) })
		a.pump("the request", func() bool { return a.boxSent() && len(chat.requests()) == 1 })
		a.typeNextInCard("typed")
		a.boxAttach(next)
		want := [][]byte{next}
		if cancelled {
			want = [][]byte{sent, next} // the turn it withdrew comes back too
			a.cancelCardSession()
			a.pump("the card gone", func() bool { return !a.box.open })
		} else {
			a.boxAskHeard("said", false)
			a.closeBox()
		}
		a.pump("the end", func() bool { return !a.sess.State.Live() })
		a.boxIn(textEditApp)
		text := "typed\nsaid"
		if cancelled {
			text = "typed"
		}
		if a.boxTextContent() != text || len(a.box.images) != len(want) || !bytes.Equal(bytes.Join(a.box.images, nil), bytes.Join(want, nil)) {
			t.Errorf("cancelled %v: the draft has %q and %d pictures, want %q and %d", cancelled, a.boxTextContent(), len(a.box.images), text, len(want))
		}
	}
}

// TestRewriteFileDuringTheAnswer: a file added while an answer is written
// shows in the composer and goes with the next instruction, also when it is
// read only after the answer's end.
func TestRewriteFileDuringTheAnswer(t *testing.T) {
	for _, tc := range []struct {
		name string
		late bool
	}{{"notes.txt", false}, {"scan.pdf", false}, {"scan.pdf", true}} {
		chat := &fakeChat{texts: []string{"A long answer, streamed in many small pieces.", "Two."}, chunkDelay: 60 * time.Millisecond}
		a := streamingBox(t, chat, true)
		first := a.sess.ID
		answered := func() bool { return a.sess.ID == first && a.sess.State == session.Done && a.boxAnswered() }
		pages := 0
		if tc.name == "scan.pdf" {
			pages = 1
		}
		old := boxReadPDF
		t.Cleanup(func() { boxReadPDF = old })
		boxReadPDF = func(string, int) (string, [][]byte, int, error) {
			if tc.late {
				a.pump("the first answer", answered)
			}
			return "file body", [][]byte{boxJPEG(t)}, 1, nil
		}
		path := filepath.Join(t.TempDir(), tc.name)
		if err := os.WriteFile(path, []byte("file body"), 0o600); err != nil {
			t.Fatal(err)
		}
		a.boxReadInputFile(path)
		a.drain(50 * time.Millisecond)
		if v := a.boxViewState(); len(v.TextSegments) != 1 || v.TextSegments[0].Source != tc.name || len(v.Thumbnails) != pages || !tc.late && !a.boxSent() {
			t.Errorf("%s, late %v: the composer shows %+v and %d pictures", tc.name, tc.late, v.TextSegments, len(v.Thumbnails))
			continue
		}
		a.pump("the first answer", answered)
		a.typeNextInCard("sum it up")
		a.boxSendNow()
		a.pump("the second answer", func() bool { return a.sess.ID != first && a.sess.State == session.Done })
		last := chat.requests()[1]
		images, _ := last["images"].([][]byte)
		if all := lastUserOf(last); !strings.Contains(all, "file body") || !strings.Contains(all, "sum it up") || len(images) != pages {
			t.Errorf("%s, late %v: sent %q with %d pictures", tc.name, tc.late, all, len(images))
		}
	}
}

// TestRewriteFileFromBeforeTheAnswer: a file added just before the answer
// began, and read after, is the next turn's too.
func TestRewriteFileFromBeforeTheAnswer(t *testing.T) {
	a := streamingBox(t, &fakeChat{texts: []string{"A long answer, streamed in many small pieces."}, chunkDelay: 60 * time.Millisecond}, true)
	a.boxConvertedLanding(a.boxGen, a.boxReserve(), boxLanding{text: "file body", source: "notes.txt"})
	if v := a.boxViewState(); len(v.TextSegments) != 1 {
		t.Errorf("the composer shows %+v", v.TextSegments)
	}
	a.pump("the answer", func() bool { return a.sess.State == session.Done && a.boxAnswered() })
	if !strings.Contains(a.boxTextContent(), "file body") {
		t.Errorf("the answer's end took the file: %q", a.boxTextContent())
	}
}
