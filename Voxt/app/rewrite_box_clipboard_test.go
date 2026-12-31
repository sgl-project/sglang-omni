package main

import (
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/egoist/mygo/transfer"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/helpertest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
)

// TestRewriteTakesTheClipboard: the Rewrite shortcut puts what was copied
// into the card by itself, with a cross to take it out, and it is sent only
// with the rest. Copied text that is selected too, a password and another
// file stay out, and a closed card keeps none of it as a draft.
func TestRewriteTakesTheClipboard(t *testing.T) {
	const copied = "The office moves on Friday."
	secret := transfer.New(transfer.NewItem(
		transfer.Bytes(transfer.Text, []byte("hunter2")),
		transfer.Bytes("org.nspasteboard.ConcealedType", []byte("1"))))
	for _, tc := range []struct {
		name string
		clip transfer.Data
		take bool // the cross is pressed
		want string
	}{
		{"text", transfer.TextData(copied), false, copied},
		{"text taken out", transfer.TextData(copied), true, ""},
		{"nothing", transfer.Data{}, false, ""},
		{"blank text", transfer.TextData(" \n "), false, ""},
		{"a password", secret, false, ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			chat := &fakeChat{text: "Kurz."}
			set, keys, tr := fileSetup(t, "", chat)
			a := newSessionApp(t, script(t), set, keys)
			front := helpertest.Apps["com.tinyspeck.slackmacgap"]
			startSaying(a, tr, "rewrite/0", front, "in German")
			tt := hudTester(a.boxView, boxWinW, boxWinH)
			tt.SetClipboardData(tc.clip)
			frames(tt)
			a.pump("a look at the clipboard", func() bool { return !a.box.clip.wanted })
			frames(tt)
			if tc.take {
				if err := tt.ClickControl("Remove pasted text"); err != nil {
					t.Fatal(err)
				}
				frames(tt)
			}
			if got := a.boxTextContent(); got != tc.want {
				t.Fatalf("the card holds %q, want %q", got, tc.want)
			}
			a.typeNextInCard("Keep it short")
			tap(a, "rewrite/0", front)
			a.pump("the words", func() bool { return a.box.held == "in German" })
			if n := len(chat.requests()); n != 0 {
				t.Fatalf("%d requests before the send", n)
			}
			a.boxSendNow()
			a.pump("the answer", func() bool { return a.answer.open && !a.sess.State.Live() })
			last := lastUserOf(chat.requests()[0])
			if !strings.Contains(last, "Keep it short") || !strings.Contains(last, "in German") || strings.Contains(last, copied) != (tc.want != "") || strings.Contains(last, "hunter2") {
				t.Errorf("sent %q", last)
			}
			frames(tt)
			if got := a.boxTextContent(); got != "" {
				t.Errorf("after the send the card holds %q again", got)
			}
		})
	}
}

func TestRewriteClipboardOnlyOnceAndNoDraft(t *testing.T) {
	a, _, _ := newTestApp(t)
	open := func(selection string) {
		tt := hudTester(a.boxView, boxWinW, boxWinH) // draws once
		tt.SetClipboardData(transfer.TextData("The office moves."))
		a.sess = session.Snapshot{ID: "before", State: session.Done}
		a.showBox(helpertest.Apps["com.tinyspeck.slackmacgap"], "s")
		frames(tt)
		if !a.box.clip.wanted {
			t.Error("the clipboard was read before the session's first snapshot")
		}
		a.sess = session.Snapshot{ID: "s", State: session.Recording, ReadingSelection: true}
		frames(tt)
		if !a.box.clip.wanted {
			t.Error("the clipboard was read while the selection was being copied")
		}
		a.sess.Selection, a.sess.ReadingSelection = selection, false
		frames(tt)
	}
	open("The office moves.\n")
	if len(a.box.textSegments) != 0 {
		t.Errorf("the selected text came again: %+v", a.box.textSegments)
	}
	a.box.text = "my own words"
	for range 2 {
		a.rememberAskDraft()
		a.dropBox()
		open("")
		if len(a.box.textSegments) != 1 || a.box.text != "my own words" {
			t.Fatalf("the card holds %+v and %q", a.box.textSegments, a.box.text)
		}
	}
	a.dropBox()
	a.askDraft = askDraft{Text: "As I said: The office moves. Tell them."}
	open("")
	if len(a.box.textSegments) != 0 {
		t.Errorf("the draft's own text came again: %+v", a.box.textSegments)
	}
	a.box.imageInfo = []boxImageInfo{{}, {Copied: true}}
	a.box.images = [][]byte{[]byte("mine"), []byte("clip")}
	a.rememberAskDraft()
	if got := a.askDraft.Images; !slices.EqualFunc(got, [][]byte{[]byte("mine")}, slices.Equal) {
		t.Errorf("the draft keeps %q", got)
	}
	// Taken out and pasted again by the user, the picture is a draft.
	a.box.thumbs = make([]*boxBitmap, 2)
	a.boxRemoveImage(1)
	a.boxAddPicture(boxPicture{data: []byte("clip")})
	a.rememberAskDraft()
	if got := len(a.askDraft.Images); got != 2 {
		t.Errorf("the draft keeps %d pictures, want 2", got)
	}
}

func TestRewriteTakesACopiedPicture(t *testing.T) {
	for _, tc := range []struct {
		options string
		want    int
	}{{",clipboard-image", 1}, {",clipboard-error", 0}} {
		t.Run(tc.options, func(t *testing.T) {
			set, keys, tr := fileSetup(t, "", &fakeChat{text: "Kurz."})
			a := newSessionApp(t, script(t)+tc.options, set, keys)
			startSaying(a, tr, "rewrite/0", helpertest.Apps["com.tinyspeck.slackmacgap"], "what is this")
			tt := hudTester(a.boxView, boxWinW, boxWinH)
			tt.SetClipboardData(transfer.New(transfer.NewItem(transfer.Bytes(transfer.PNG, []byte("png")))))
			frames(tt)
			a.pump("the picture", func() bool { return !a.box.clip.wanted && a.boxPending == 0 })
			if len(a.box.images) != tc.want || a.box.err != "" {
				t.Errorf("%d pictures, error %q", len(a.box.images), a.box.err)
			}
			a.box.clip.wanted = true // the same one again, as beside a draft that has it
			frames(tt)
			a.pump("the picture again", func() bool { return !a.box.clip.wanted && a.boxPending == 0 })
			if len(a.box.images) != tc.want {
				t.Errorf("%d pictures after the same one again", len(a.box.images))
			}
		})
	}
}

// TestRewriteSelectionAndClipboardEachHaveACross: either can be useless for
// what is asked, so each has its own cross, at the same place.
func TestRewriteSelectionAndClipboardEachHaveACross(t *testing.T) {
	for _, gone := range []string{"Remove selected text", "Remove pasted text"} {
		t.Run(gone, func(t *testing.T) {
			a, _, _ := newTestApp(t)
			tt := hudTester(a.boxView, boxWinW, boxWinH)
			tt.SetClipboardData(transfer.TextData("The office moves."))
			a.showBox(helpertest.Apps["com.tinyspeck.slackmacgap"], "s")
			a.sess = session.Snapshot{ID: "s", Selection: "Lunch is at noon.", State: session.Recording}
			frames(tt)
			frames(tt)
			selection, ok := tt.Find("Remove selected text")
			copied, okCopied := tt.Find("Remove pasted text")
			if !ok || !okCopied || selection.X != copied.X || selection.W != copied.W || selection.Y >= copied.Y {
				t.Fatalf("the crosses are at %+v and %+v", selection, copied)
			}
			if err := tt.ClickControl(gone); err != nil {
				t.Fatal(err)
			}
			frames(tt)
			wantSelection, wantCopied := "Lunch is at noon.", "The office moves."
			if gone == "Remove selected text" {
				wantSelection = ""
			} else {
				wantCopied = ""
			}
			if suppressed, _ := a.boxShare.automaticSuppressed(); a.boxSelection() != wantSelection || a.boxTextContent() != wantCopied || suppressed != (wantSelection == "") {
				t.Errorf("the card holds %q and %q, the selection kept from the send: %v", a.boxSelection(), a.boxTextContent(), suppressed)
			}
		})
	}
}

// TestRewritePasteAfterTheCopyComesOnce: ⌘V right after the card opened pastes
// what the card took from the clipboard by itself. It stays there once, now as
// the user's own, and goes with the request once.
func TestRewritePasteAfterTheCopyComesOnce(t *testing.T) {
	for _, name := range []string{"picture", "file"} {
		t.Run(name, func(t *testing.T) {
			chat := &fakeChat{text: "Kurz."}
			set, keys, tr := fileSetup(t, "", chat)
			a := newSessionApp(t, script(t), set, keys)
			startSaying(a, tr, "rewrite/0", helpertest.Apps["com.tinyspeck.slackmacgap"], "what is this")
			clipboard, want := transfer.New(transfer.NewItem(transfer.Bytes("image/jpeg", boxJPEG(t)))), "1 []"
			if name == "file" {
				path := filepath.ToSlash(boxTestFiles(t, "notes.md")[0])
				clipboard = transfer.New(transfer.NewItem(transfer.Bytes(transfer.FileList, []byte("file:///"+strings.TrimPrefix(path, "/")))))
				want = "0 [notes.md]"
			}
			tt := hudTester(a.boxView, boxWinW, boxWinH)
			tt.SetClipboardData(clipboard)
			frames(tt)
			a.pump("the copy", func() bool { return !a.box.clip.wanted && a.boxPending == 0 && boxAdds(a.app) == want })
			a.box.focusText = true
			frames(tt)
			seq := a.boxSeq
			tt.Command("paste")
			frames(tt)
			a.pump("the paste", func() bool { return a.boxSeq > seq && a.boxPending == 0 })
			if got := boxAdds(a.app); got != want {
				t.Fatalf("after the paste the card holds %s, want %s", got, want)
			}
			if a.rememberAskDraft(); len(a.askDraft.Images)+len(a.askDraft.Segments) != 1 {
				t.Errorf("the draft keeps %d pictures and %d files, want the pasted one", len(a.askDraft.Images), len(a.askDraft.Segments))
			}
			a.boxSendNow()
			a.pump("the answer", func() bool { return len(chat.requests()) == 1 && !a.sess.State.Live() })
			images, _ := chat.requests()[0]["images"].([][]byte)
			if name == "picture" && len(images) != 1 {
				t.Errorf("sent %d pictures", len(images))
			}
		})
	}
}
