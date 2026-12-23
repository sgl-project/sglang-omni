package main

import (
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
)

func TestTaskFocusedSpeech(t *testing.T) {
	a, tt, runs := voiceTaskCardWithText(t, "more detail", "More detail.")
	item := a.tasks.items[0]
	a.panelShowTask(item.id)
	self := proto.App{BundleID: selfBundleID}
	for i, binding := range []string{"transcribe/0", hotkey.Task} {
		prev := a.sess.ID
		tap(a, binding, self)
		a.pump("focused recording", func() bool { return a.sess.ID != prev && a.sess.State == session.Recording })
		if !a.taskVoiceOnCard() || a.tasks.heardFor != item.id {
			t.Fatal("lost focus", binding)
		}
		a.speak()
		tap(a, binding, self)
		a.pump("recognized follow-up", func() bool { return a.sess.State.Ended() })
		frames(tt)
		if a.tasks.to != item.id || a.tasksUI.draft != "More detail." || a.tasks.selection.Text != "" || len((*runs)[0].said) != i+1 {
			t.Fatal("wrong draft or premature send", a.tasksUI.draft, a.tasks.to)
		}
		tt.Key(0, ui.KeyEnter)
		frames(tt)
		a.pump("confirmed follow-up", func() bool { return !a.tasks.sending })
		if len(*runs) != 1 || len((*runs)[0].said) != i+2 || item.field != "original" || item.target != panelNotes {
			t.Fatal("lost conversation or insertion target")
		}
		if i == 0 {
			answer(a.app, item, "Plan ready.")
		}
	}
}

func TestTaskFocusedSpeechIsolation(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	first := r.begin("first")
	second := r.begin("second")
	a.panelShowTask(first.id)
	if !a.focusedTaskSpeech() {
		t.Fatal("selected working task should accept speech")
	}
	a.panelFocused(false)
	if a.focusedTaskSpeech() {
		t.Fatal("background task took dictation")
	}
	a.panelFocused(true)
	a.taskKeyPressed()
	a.panelShowTask(second.id)
	a.sessionEnded(session.Snapshot{ID: "late", State: session.Done, Task: true, Result: "for first"})
	if first.waitingDraft == nil || first.waitingDraft.text != "for first" || a.tasksUI.draft != "" || a.panel.current != second.id {
		t.Fatal("late speech switched tasks")
	}
	r.change(second, func(s *harness.Snapshot) { s.State = harness.Asking; s.Asks = []harness.Ask{{ID: "permit"}} })
	if a.focusedTaskSpeech() {
		t.Fatal("pending permission took dictation")
	}
}

func TestTaskFocusedVoiceCommand(t *testing.T) {
	for _, tc := range []struct {
		name, raw, result, draft string
		stop                     bool
	}{
		{"explicit", "停止当前任务", "停止当前任务。", "", true},
		{"cleanupChangedMeaning", "不要停止当前任务", "停止当前任务。", "", false},
		{"draft", "停止当前任务", "停止当前任务。", "please translate", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			a, _, runs := voiceTaskCardWithText(t, tc.raw, tc.result)
			item := a.tasks.items[0]
			a.panelShowTask(item.id)
			if tc.draft != "" {
				a.talkToTask(item.id)
				a.tasksUI.draft = tc.draft
			}
			self := proto.App{BundleID: selfBundleID}
			tap(a, hotkey.Task, self)
			a.pump("recording command", func() bool { return a.sess.State == session.Recording })
			a.speak()
			tap(a, hotkey.Task, self)
			a.pump("recognized command", func() bool { return a.sess.State.Ended() })
			if tc.name == "cleanupChangedMeaning" && a.tasksUI.draft != tc.raw {
				t.Fatalf("cleanup reversed the instruction in the draft: %q", a.tasksUI.draft)
			}
			run := (*runs)[0]
			stopped := len(run.did) > 0 && run.did[len(run.did)-1] == "stop"
			if stopped != tc.stop || len(run.said) != 1 || (a.tasksUI.draft == "") != tc.stop {
				t.Fatalf("raw=%q result=%q draft=%q actions=%v", a.sess.Raw, a.sess.Result, a.tasksUI.draft, run.did)
			}
		})
	}
}

func TestTaskFocusedSpeechBeforeSend(t *testing.T) {
	a, tt, runs := voiceTaskCardWithText(t, "只看高铁", "只看高铁。")
	item := a.tasks.items[0]
	a.panelShowTask(item.id)
	self := proto.App{BundleID: selfBundleID}
	for _, want := range []string{"只看高铁。", "只看高铁。\n只看高铁。"} {
		prev := a.sess.ID
		tap(a, hotkey.Task, self)
		a.pump("next recording", func() bool { return a.sess.ID != prev && a.sess.State == session.Recording })
		a.speak()
		tap(a, hotkey.Task, self)
		a.pump("append speech", func() bool { return a.sess.State.Ended() })
		frames(tt)
		if a.tasks.to != item.id || a.tasksUI.draft != want || len(*runs) != 1 || len((*runs)[0].said) != 1 {
			t.Fatalf("lost or sent a recording before review: %q, %v", a.tasksUI.draft, (*runs)[0].said)
		}
	}
}

func TestTaskVoiceResumeRequiresStableState(t *testing.T) {
	const words = "继续当前任务"
	a, _, runs := voiceTaskCardWithText(t, words, words)
	item := a.tasks.items[0]
	a.panelShowTask(item.id)
	self := proto.App{BundleID: selfBundleID}
	tap(a, hotkey.Task, self)
	a.pump("recording while working", func() bool { return a.sess.State == session.Recording })
	a.speak()
	change(a.app, item, func(s *harness.Snapshot) { s.State = harness.Stopped })
	tap(a, hotkey.Task, self)
	a.pump("recognized after stopping", func() bool { return a.sess.State.Ended() && !a.tasks.sending })
	if len((*runs)[0].said) != 1 || a.tasksUI.draft != words || a.tasks.to != item.id {
		t.Fatalf("restarted a task that stopped during recording: sent=%v draft=%q", (*runs)[0].said, a.tasksUI.draft)
	}
}
