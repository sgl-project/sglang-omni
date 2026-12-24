package main

import (
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// Only an explicit command for the focused task consumes speech. Bare "stop"
// may refer to recording, and the runtime cannot suspend a process in place.
// Anything ambiguous stays in the normal draft for review.
func (a *app) controlTaskByVoice(text, to string) bool {
	p := &a.panel
	if to == "" || p.current != to || a.tasks.to != to || !p.draft || !p.keyed ||
		!a.taskInFront() || !a.panelVisible() || a.quitting || a.tasks.sending ||
		a.tasksUI.draft != "" || a.tasks.selection != (taskSelection{}) {
		return false
	}
	item := a.task(to)
	if item == nil || item.sending || item.inserting || item.waitingDraft != nil || item.currentMail() != nil {
		return false
	}
	s := item.snap
	if len(s.Asks) != 0 {
		return false
	}
	// A request may have arrived before the panel received the next snapshot.
	if item.run != nil {
		now := item.run.Snapshot()
		if now.ID != s.ID || now.State != s.State || !now.Started.Equal(s.Started) || len(now.Asks) != 0 {
			return false
		}
		s = now
	}
	words := strings.ToLower(strings.TrimSpace(text))
	switch strings.TrimRight(words, "。！.!？?") {
	case "当前任务到哪了", "当前任务进度", "查看当前任务进度", "这个任务怎么样了", "task status", "show task progress", "how is this task going":
		status, _ := taskStatus(i18n.CurrentTranslator(), s)
		if s.State == harness.Working && len(s.Todos) > 0 {
			status = i18n.T("Working · %d of %d completed", s.CompletedTodos(), len(s.Todos))
		}
		a.collapseTaskDraft()
		p.draft = false
		a.syncTaskPanel()
		a.showNotice(sessionNotice{text: status, info: true})
		return true
	}
	resume := false
	switch taskVoiceAction(words) {
	case "stop":
		if s.State != harness.Working || item.run == nil {
			return false
		}
	case "resume":
		if s.State != harness.Stopped && s.State != harness.Failed && !(s.State == taskInterrupted && s.ID != "") {
			return false
		}
		if !a.prefs.Features.TaskTold || taskNeedsReview(s, false) || taskNeedsReview(item.snap, false) || a.taskModelProblem(item) != nil {
			return false
		}
		resume = true
	default:
		return false
	}
	a.collapseTaskDraft()
	p.draft = false
	if resume {
		a.continueTask(to)
	} else {
		a.stopTask(to)
	}
	a.syncTaskPanel()
	return true
}

func taskVoiceAction(text string) string {
	switch strings.TrimRight(strings.ToLower(strings.TrimSpace(text)), "。！.!") {
	case "停止当前任务", "取消当前任务", "停止这个任务", "取消这个任务",
		"stop this task", "cancel this task", "stop the current task", "cancel the current task":
		return "stop"
	case "继续当前任务", "继续这个任务", "恢复当前任务", "恢复这个任务",
		"resume this task", "continue this task", "resume the current task", "continue the current task":
		return "resume"
	}
	return ""
}

// A cleanup rewrite can drop a negation or turn a question into an instruction.
// Keep the original words for review if the action changes in either direction.
func taskVoiceDraft(raw, result string) string {
	if strings.TrimSpace(raw) != "" && taskVoiceAction(raw) != taskVoiceAction(result) {
		return raw
	}
	return result
}
