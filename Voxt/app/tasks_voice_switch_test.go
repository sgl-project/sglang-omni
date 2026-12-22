package main

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
)

func TestTaskVoiceSwitch(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	one := r.begin("plan")
	two := r.begin("review")
	speak := func(text string) bool {
		id := a.panel.current
		a.talkToTask(id)
		a.captureTaskVoiceTabs()
		return a.taskVoiceSwitch(id, text)
	}
	a.panelShowTask(one.id)
	a.talkToTask(one.id)
	a.tasksUI.draft = "unsent"
	if !speak("切换到第二个任务。") || a.panel.current != two.id || a.panel.draft || a.tasksUI.draft != "" {
		t.Fatal("wrong tab or stale draft")
	}
	if !speak("Switch to task Plan.") || a.panel.current != one.id || a.tasksUI.draft != "unsent" {
		t.Fatal("lost draft")
	}
	if speak("帮我总结下一个任务") || !speak("下一个任务") || a.panel.current != two.id || !speak("上一个任务") || a.panel.current != one.id {
		t.Fatal("relative switch")
	}
	if !speak("切换到第9个任务") || a.panel.current != one.id {
		t.Fatal("missing tab")
	}
	if !speak("显示任务列表") || a.shownPath() != tasksPath || a.tasksUI.draft != "unsent" {
		t.Fatal("task list lost draft")
	}
	for _, run := range *r.runs {
		if len(run.said) != 1 {
			t.Fatal("sent a navigation command")
		}
	}
}

func TestTaskVoiceSwitchGuards(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	first := r.begin("same")
	second := r.begin("same")
	a.panelShowTask(first.id)
	a.talkToTask(first.id)
	a.captureTaskVoiceTabs()
	if !a.taskVoiceSwitch(first.id, "切换到任务 same") || a.panel.current != first.id || a.notice == nil {
		t.Fatal("ambiguous title")
	}
	a.captureTaskVoiceTabs()
	a.panel.ids[0], a.panel.ids[1] = second.id, first.id
	if !a.taskVoiceSwitch(first.id, "切换到第一个任务") || a.panel.current != first.id {
		t.Fatal("renumbered during recognition")
	}
	a.captureTaskVoiceTabs()
	first.snap.Asks = []harness.Ask{{ID: "pending"}}
	if !a.taskVoiceSwitch(first.id, "下一个任务") || a.panel.current != first.id || len(first.snap.Asks) != 1 {
		t.Fatal("pending approval")
	}
}
