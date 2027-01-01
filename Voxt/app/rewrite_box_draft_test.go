package main

import (
	"bytes"
	"context"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func TestAskDraftSurvivesRestartWithHistory(t *testing.T) {
	dir := t.TempDir()
	jpeg := boxJPEG(t)
	t.Run("save", func(t *testing.T) {
		a := newSessionAppIn(t, dir, "", func(s *settings.Settings) {
			s.Privacy.KeepHistory = true
		}, nil)
		a.boxIn(textEditApp)
		a.box.text = "Unsaved question"
		a.boxAttach(jpeg)
		a.closeBox()
		if _, ok, err := a.lib.store.Documents().Get(context.Background(), askDraftKey); err != nil || !ok {
			t.Fatalf("draft missing: %v, %v", ok, err)
		}
	})
	a := newSessionAppIn(t, dir, "", func(s *settings.Settings) {
		s.Privacy.KeepHistory = true
	}, nil)
	a.loadAskDraft()
	a.pump("the saved draft", func() bool { return a.askDraft.Text != "" })
	a.boxIn(textEditApp)
	if a.box.text != "Unsaved question" || len(a.box.images) != 1 || !bytes.Equal(a.box.images[0], jpeg) {
		t.Fatalf("restored text %q, pictures %d", a.box.text, len(a.box.images))
	}
	a.closeBox()
	a.updateSettings(func(s *settings.Settings) { s.Privacy.KeepHistory = false })
	a.pump("draft removed from disk", func() bool {
		_, ok, err := a.lib.store.Documents().Get(context.Background(), askDraftKey)
		return err == nil && !ok
	})
	a.boxIn(textEditApp)
	if a.box.text != "Unsaved question" || len(a.box.images) != 1 {
		t.Fatal("the draft should stay in memory when history is off")
	}
}

// Voxt quits while a question is on its way: the question, its picture and
// what was typed after it are in the draft of the next start.
func TestQuitKeepsTheTurnBeingSent(t *testing.T) {
	dir := t.TempDir()
	jpeg := boxJPEG(t)
	chat := &fakeChat{text: "unused", delay: 10 * time.Second}
	t.Run("quit", func(t *testing.T) {
		set, keys, _ := fileSetup(t, "", chat)
		a := newSessionAppIn(t, dir, "", func(s *settings.Settings) {
			set(s)
			s.Privacy.KeepHistory = true
		}, keys)
		a.boxIn(textEditApp)
		a.box.text = "Asked"
		a.boxAttach(jpeg)
		a.boxSendNow()
		a.pump("the request", func() bool { return a.boxSent() && len(chat.requests()) == 1 })
		a.typeNextInCard("next")
		a.quit()
	})
	a := newSessionAppIn(t, dir, "", func(s *settings.Settings) { s.Privacy.KeepHistory = true }, nil)
	a.loadAskDraft()
	a.pump("the saved draft", func() bool { return a.askDraft.Text != "" })
	if a.askDraft.Text != "Asked\nnext" || len(a.askDraft.Images) != 1 || !bytes.Equal(a.askDraft.Images[0], jpeg) {
		t.Errorf("the draft has %q and %d pictures", a.askDraft.Text, len(a.askDraft.Images))
	}
}

func TestSessionDraftClicks(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	a.setSessionsOn(true)
	a.boxIn(panelNotes)
	a.box.area = ovTestArea
	f := a.boxFrame()
	b := hudTester(a.boxView, f.Width, f.Height)
	b.SetFocused(true)
	frames(b)
	b.Type("first")
	frames(b)
	if !a.boxPasteText(strings.Repeat("paragraph\n", 5)) {
		t.Fatal("paste")
	}
	frames(b)
	first := a.boxTextContent()
	if !strings.Contains(first, "first") || !strings.Contains(first, "paragraph") {
		t.Fatal(first)
	}
	click(t, b, "New session")
	click(t, b, "New rewrite")
	frames(b)
	if a.boxTextContent() != "" {
		t.Fatal("new session inherited input")
	}
	b.Type("second")
	frames(b)
	if a.boxTextContent() != "second" {
		t.Fatal(a.boxTextContent())
	}
	click(t, b, "Session 1")
	if a.slot != 0 || a.boxTextContent() != first {
		t.Fatalf("first %q want %q", a.boxTextContent(), first)
	}
	click(t, b, "Session 2")
	if a.slot != 1 || a.boxTextContent() != "second" {
		t.Fatalf("second %q", a.boxTextContent())
	}
	b.Type("!")
	frames(b)
	second := a.boxTextContent()
	if !strings.Contains(second, "!") || !strings.Contains(second, "second") {
		t.Fatal(second)
	}
	a.panelListen()
	a.tasksUI.draft = "independent"
	a.switchSession(0)
	if a.boxTextContent() != first {
		t.Fatal(a.boxTextContent())
	}
	a.sessionShortcut(2, false)
	if !a.taskInFront() || a.tasksUI.draft != "independent" {
		t.Fatal("task draft")
	}
	a.switchSession(1)
	if a.boxTextContent() != second {
		t.Fatal(a.boxTextContent())
	}
}

func TestSessionDraftImagesAndDeletion(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.setSessionsOn(true)
	a.boxIn(textEditApp)
	first := a.slot
	a.box.text = "private"
	a.boxAttach(boxJPEG(t))
	a.closeBox()
	a.newSession()
	a.boxIn(textEditApp)
	if a.box.text != "" || len(a.box.images) != 0 {
		t.Fatal("new session inherited a closed draft")
	}
	a.switchSession(first)
	if a.box.text != "private" || len(a.box.images) != 1 {
		t.Fatal("return lost text or attachment")
	}
	a.deleteSession(first)
	if a.box.text != "" || len(a.box.images) != 0 {
		t.Fatal("deletion moved the old draft into its neighbour")
	}
}
