package main

import (
	"slices"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// The task waits from the first edit until the new words went out, and the
// gateway has them before it hears that the user is done.
func TestSGLivePausesForAFollowUp(t *testing.T) {
	a, item := speakToSGLive(t, sgliveEndpoint(t, "composing"), "start the long job")
	a.pump("an action", func() bool { return len(item.snap.Steps) > 0 })
	if card := sgliveCard(a, item); card.Status == "Paused" {
		t.Fatal("paused with no draft")
	}
	a.tasksUI.draft, a.tasks.to = "write Ada in the name box", item.id
	a.editTaskDraft(item.id)
	if card := sgliveCard(a, item); card.Status != "Paused" || card.Hint != "It goes on after you send your words, or stop editing them." {
		t.Fatalf("status %q, hint %q", card.Status, card.Hint)
	}
	link := item.run.(*sgliveRun).link
	a.pump("the pause to go out", func() bool {
		link.mu.Lock()
		defer link.mu.Unlock()
		return link.told
	})
	a.sendTask()
	a.pump("the end", func() bool { return !a.tasks.sending && !item.snap.State.Busy() })
	if item.snap.Result != "The name is Ada." || a.taskComposing() {
		t.Fatalf("result %q, composing %v", item.snap.Result, a.taskComposing())
	}
}

// The user composes from the start of the recording until the draft is gone,
// without a gap while the speech is recognised.
func TestSGLiveComposing(t *testing.T) {
	_, keys, _ := fileSetup(t, "tidy up", &fakeChat{text: "tidy up"})
	a := newSessionApp(t, script(t, hotkeyLine(0, hotkey.Task, proto.PhaseTrigger)), func(s *settings.Settings) {
		s.Audio.Sounds = false
		s.Features.Task = settings.Hotkey{Keys: "RightShift", Trigger: settings.TriggerTap}
		s.Features.TasksOn, s.Features.TaskTold = true, true
	}, keys)
	a.homeDir = t.TempDir()
	a.useSGLive("ws://127.0.0.1:1/ws")
	var told []bool
	a.tellComposing = func(on bool) {
		if len(told) == 0 || told[len(told)-1] != on {
			told = append(told, on)
		}
	}
	a.syncTaskComposing()
	a.pump("the recording", func() bool { return a.sess.State == session.Recording })
	if !slices.Equal(told, []bool{false, true}) {
		t.Fatalf("while recording: %v", told)
	}
	a.speak()
	a.hotkeyFired(proto.HotkeyEventParams{Binding: hotkey.FinishID, Phase: proto.PhaseTrigger, Behavior: proto.BehaviorTap})
	a.pump("the draft", func() bool { return a.tasksUI.draft == "tidy up" && !a.sess.State.Live() })
	if !slices.Equal(told, []bool{false, true}) {
		t.Fatalf("with a draft: %v", told)
	}
	a.tasksUI.draft = ""
	a.editTaskDraft("")
	if !slices.Equal(told, []bool{false, true, false}) {
		t.Fatalf("without the draft: %v", told)
	}
}

// An unfinished draft holds the task only while the user edits it.
func TestSGLiveUnfinishedDraft(t *testing.T) {
	const hint = "It goes on after you send your words, or stop editing them."
	begin := func(t *testing.T) (*panelRig, *taskItem, *[]bool) {
		r, told := newPanelRig(t), []bool{false}
		r.a.tellComposing = func(on bool) {
			if told[len(told)-1] != on {
				told = append(told, on)
			}
		}
		item := r.begin("tidy up")
		change(r.a, item, func(s *harness.Snapshot) {
			s.Words = []string{"tidy up", "the desk", "the shelf", "the floor", "the kitchen", "the garden", "the garage"}
			for range 20 {
				s.Steps = append(s.Steps, harness.Step{Tool: screenTool, Detail: "click Next", Done: true})
			}
		})
		r.a.panelShowTask(item.id)
		r.a.talkToTask(item.id)
		frames(r.tt)
		told = []bool{false}
		r.tt.Type("and the")
		frames(r.tt)
		if !slices.Equal(told, []bool{false, true}) || r.a.tasksUI.draft != "and the" {
			t.Fatalf("while typing: %v, draft %q", told, r.a.tasksUI.draft)
		}
		return r, item, &told
	}
	t.Run("left alone", func(t *testing.T) {
		r, item, told := begin(t)
		r.wait(sgliveDraftHold - time.Second)
		r.tt.Type(" sink")
		frames(r.tt)
		r.wait(sgliveDraftHold - time.Second)
		if !slices.Equal(*told, []bool{false, true}) || !r.a.taskPaused(item) {
			t.Fatalf("after a change: %v", *told)
		}
		r.wait(time.Second)
		if !slices.Equal(*told, []bool{false, true, false}) || r.a.taskPaused(item) || r.a.tasksUI.draft != "and the sink" {
			t.Fatalf("left alone: %v, draft %q", *told, r.a.tasksUI.draft)
		}
		r.tt.Type("s")
		if frames(r.tt); !r.a.taskPaused(item) {
			t.Fatal("not paused by the next change")
		}
	})
	t.Run("another window", func(t *testing.T) {
		r, _, told := begin(t)
		r.tt.SetFocused(false)
		frames(r.tt)
		if !slices.Equal(*told, []bool{false, true, false}) || r.a.tasksUI.draft != "and the" {
			t.Fatalf("%v, draft %q", *told, r.a.tasksUI.draft)
		}
	})
	t.Run("card folded", func(t *testing.T) {
		r, _, told := begin(t)
		r.a.panelFold()
		if !slices.Equal(*told, []bool{false, true, false}) || r.a.tasksUI.draft != "and the" {
			t.Fatalf("%v, draft %q", *told, r.a.tasksUI.draft)
		}
	})
	// The press takes the focus. The old task must not act before the words go out.
	t.Run("send pressed", func(t *testing.T) {
		r, _, told := begin(t)
		send, ok := r.tt.Find("Send")
		if !ok {
			t.Fatal("no Send")
		}
		r.tt.Press(send.X+send.W/2, send.Y+send.H/2)
		if frames(r.tt); !slices.Equal(*told, []bool{false, true}) {
			t.Fatalf("%v", *told)
		}
	})
	t.Run("the hint is in sight", func(t *testing.T) {
		r, _, _ := begin(t)
		before, ok := r.tt.Find(hint)
		r.a.tasksUI.panelScroll.Y = 0
		r.tt.Frame()
		if after, _ := r.tt.Find(hint); !ok || after != before || after.Y+after.H > float32(r.view().Height) {
			t.Fatalf("hint %+v, then %+v after the card scrolled", before, after)
		}
	})
}
