package main

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
)

func TestTaskVoiceControl(t *testing.T) {
	for _, command := range []string{"停止当前任务。", "取消这个任务！", "Cancel this task."} {
		t.Run(command, func(t *testing.T) {
			r := newPanelRig(t)
			a := r.a
			item := r.begin("summarize")
			other := r.begin("translate")
			a.panelShowTask(item.id)
			a.talkToTask(item.id)
			run := item.run.(*fakeTask)
			before := len(run.did)
			if a.controlTaskByVoice(command, other.id) || !a.controlTaskByVoice(command, item.id) {
				t.Fatal("command did not stay with selected task")
			}
			if len(run.did) != before+1 || run.did[before] != "stop" || a.panel.draft || !a.panel.open || a.panel.current != item.id {
				t.Fatal("expected one stop on the selected card", run.did)
			}
			r.change(item, func(s *harness.Snapshot) {
				s.State = harness.Stopped
				s.Steps = []harness.Step{{Tool: "read", Done: true}}
			})
			a.talkToTask(item.id)
			if !a.controlTaskByVoice("继续当前任务", item.id) || len(run.said) != 2 || a.panel.draft || a.tasks.to != "" || a.panel.current != item.id {
				t.Fatal("could not resume on the same card", run.said)
			}
		})
	}
}

func TestTaskVoiceControlGuards(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	item := r.begin("check report")
	a.panelShowTask(item.id)
	a.talkToTask(item.id)
	run := item.run.(*fakeTask)
	before := len(run.did)
	check := func(cmd string) {
		t.Helper()
		if a.controlTaskByVoice(cmd, item.id) || len(run.did) != before || len(run.said) != 1 || !a.panel.draft {
			t.Fatal("unexpected action", cmd, run.did, run.said)
		}
	}
	for _, cmd := range []string{"继续", "暂停当前任务", "别停止当前任务", "停止当前任务？", "取消当前任务并发邮件", "stop", "resume this task"} {
		check(cmd)
	}
	a.tasksUI.draft = "typed"
	check("停止当前任务")
	a.tasksUI.draft = ""
	a.tasks.selection.Text = "selection"
	check("停止当前任务")
	a.tasks.selection = taskSelection{}
	a.panelFocused(false)
	check("停止当前任务")
	a.panelFocused(true)
	run.mu.Lock()
	run.snap.Asks = []harness.Ask{{ID: "ask"}}
	run.mu.Unlock()
	check("停止当前任务")
	r.change(item, func(s *harness.Snapshot) {
		s.Asks = nil
		s.State = harness.Failed
		s.Steps = []harness.Step{{Tool: "send_email", Failed: true}}
	})
	check("继续当前任务")
}

func TestTaskVoiceProgress(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	item := r.begin("review")
	a.panelShowTask(item.id)
	r.change(item, func(s *harness.Snapshot) {
		s.Todos = []harness.Todo{{Status: "completed"}, {Status: "in_progress"}}
	})
	run := item.run.(*fakeTask)
	before := len(run.did)
	for _, cmd := range []string{"当前任务到哪了？", "Task status."} {
		a.talkToTask(item.id)
		if !a.controlTaskByVoice(cmd, item.id) || a.notice == nil || a.notice.text != "Working · 1 of 2 completed" || a.panel.draft || a.panel.current != item.id || len(run.said) != 1 || len(run.did) != before {
			t.Fatal("progress query changed the task or lost progress", a.notice, run.did)
		}
	}
}

func TestTaskVoiceDraft(t *testing.T) {
	for _, tc := range []struct{ raw, result, want string }{
		{"别继续当前任务", "继续当前任务。", "别继续当前任务"},
		{"停止当前任务？", "停止当前任务。", "停止当前任务？"},
		{"Stop this task", "Resume this task.", "Stop this task"},
		{"resume this task", "Resume this task.", "Resume this task."},
		{"只看高铁", "只看高铁。", "只看高铁。"},
		{"", "继续这个任务", "继续这个任务"},
	} {
		if got := taskVoiceDraft(tc.raw, tc.result); got != tc.want {
			t.Errorf("%q / %q: got %q, want %q", tc.raw, tc.result, got, tc.want)
		}
	}
}
