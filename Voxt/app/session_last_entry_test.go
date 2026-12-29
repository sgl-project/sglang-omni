package main

import (
	"fmt"
	"strings"
	"testing"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func pasteLastMenuItem(t *testing.T, a *app) *mygo.MenuItem {
	t.Helper()
	for _, item := range a.trayItems() {
		if strings.HasPrefix(item.Label, "Paste the last result") {
			return item
		}
	}
	t.Fatal("Paste the last result is not in the menu bar")
	return nil
}

func clickPasteLastMenu(t *testing.T, a *sessionApp, want int) {
	t.Helper()
	item := pasteLastMenuItem(t, a.app)
	if item.Disabled {
		t.Fatal("Paste the last result is disabled")
	}
	item.Click(item, nil)
	a.pump(fmt.Sprintf("menu paste %d", want), func() bool { return len(a.pasted()) >= want })
}

func firePasteLast(t *testing.T, a *sessionApp, want int) {
	t.Helper()
	a.hotkeyFired(proto.HotkeyEventParams{Binding: "paste-last", Phase: proto.PhaseTrigger, Behavior: proto.BehaviorTap})
	a.pump(fmt.Sprintf("shortcut paste %d", want), func() bool { return len(a.pasted()) >= want })
}

func TestPasteLastMenuAndShortcutRepeatAfterNormalEnd(t *testing.T) {
	set, keys, _ := fileSetup(t, "hello aura link", &fakeChat{text: "Hello, VoxtNew."})
	a := newSessionApp(t, script(t,
		hotkeyLine(0, "transcribe/0", proto.PhaseTrigger),
		hotkeyLine(400, "transcribe/0", proto.PhaseTrigger),
	), set, keys)
	a.pump("the end", func() bool { return a.sess.State.Ended() })
	if a.sess.State != session.Done || a.mgr.Last() != "Hello, VoxtNew." {
		t.Fatalf("end %+v last %q", a.sess, a.mgr.Last())
	}
	clickPasteLastMenu(t, a, 2)
	clickPasteLastMenu(t, a, 3)
	firePasteLast(t, a, 4)
	firePasteLast(t, a, 5)
	for _, p := range a.pasted()[1:] {
		if p.Text != "Hello, VoxtNew." {
			t.Errorf("wrong paste %+v", p)
		}
	}
}

func TestPasteLastAfterInterruptionAndNewInput(t *testing.T) {
	chat := &fakeChat{text: "First result."}
	set, keys, tr := fileSetup(t, "first result", chat)
	a := newSessionApp(t, script(t,
		hotkeyLine(0, "transcribe/0", proto.PhaseTrigger),
		hotkeyLine(400, "transcribe/0", proto.PhaseTrigger),
		hotkeyLine(900, "transcribe/0", proto.PhaseTrigger),
		hotkeyLine(1300, proto.HotkeyCancel, proto.PhaseTrigger),
		hotkeyLine(1800, "transcribe/0", proto.PhaseTrigger),
		hotkeyLine(2200, "transcribe/0", proto.PhaseTrigger),
	), set, keys)
	a.pump("the first end", func() bool { return a.sess.State.Ended() })
	if a.mgr.Last() != "First result." {
		t.Fatalf("first last %q", a.mgr.Last())
	}
	a.pump("the interrupted end", func() bool { return a.sess.State == session.Cancelled })
	if a.mgr.Last() != "First result." {
		t.Fatalf("interrupted last %q", a.mgr.Last())
	}
	clickPasteLastMenu(t, a, len(a.pasted())+1)
	firePasteLast(t, a, len(a.pasted())+1)

	tr.setText("second result")
	chat.text = "Second result."
	a.pump("the new end", func() bool { return a.sess.State == session.Done && a.sess.Result == "Second result." })
	if a.mgr.Last() != "Second result." {
		t.Fatalf("new last %q", a.mgr.Last())
	}
	clickPasteLastMenu(t, a, len(a.pasted())+1)
	if got := a.pasted()[len(a.pasted())-1].Text; got != "Second result." {
		t.Fatalf("new paste %q", got)
	}
}

// The last insert stays available over a restart with history on or off. Its
// own document keeps it independent of the full history.
func TestPasteLastAfterRestart(t *testing.T) {
	for _, keepHistory := range []bool{true, false} {
		t.Run(fmt.Sprintf("history_%t", keepHistory), func(t *testing.T) {
			dir := t.TempDir()
			t.Run("complete", func(t *testing.T) {
				set, keys, _ := fileSetup(t, "hello aura link", &fakeChat{text: "Hello, VoxtNew."})
				a := newSessionAppIn(t, dir, script(t,
					hotkeyLine(0, "transcribe/0", proto.PhaseTrigger),
					hotkeyLine(400, "transcribe/0", proto.PhaseTrigger),
				), func(s *settings.Settings) {
					set(s)
					s.Privacy.KeepHistory = keepHistory
				}, keys)
				a.pump("the end", func() bool { return a.sess.State.Ended() })
				if a.mgr.Last() != "Hello, VoxtNew." {
					t.Fatalf("last %q", a.mgr.Last())
				}
			})
			t.Run("restart", func(t *testing.T) {
				a := newSessionAppIn(t, dir, "", func(s *settings.Settings) { s.Privacy.KeepHistory = keepHistory }, nil)
				a.pump("restored last", func() bool { return a.mgr.Last() != "" })
				if a.mgr.Last() != "Hello, VoxtNew." {
					t.Fatalf("restored last %q", a.mgr.Last())
				}
				clickPasteLastMenu(t, a, 1)
				clickPasteLastMenu(t, a, 2)
				for _, p := range a.pasted() {
					if p.Text != "Hello, VoxtNew." {
						t.Errorf("wrong paste %+v", p)
					}
				}
			})
		})
	}
}
