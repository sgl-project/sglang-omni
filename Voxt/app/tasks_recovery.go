package main

import (
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// Only a turn that never started would replay the original words.
func (item *taskItem) needsTaskSource() bool {
	s := item.snap
	return item.missingSource && (s.State == harness.Failed || s.State == harness.Stopped) && !taskBegan(s) && len(s.Words) > 0
}

// A tool can complete externally before its response arrives. In particular,
// a failed click or a tool call missing its saved input is not proof that a
// submission failed. Require new instructions rather than replaying a turn.
func taskNeedsReview(s harness.Snapshot, retryDictation bool) bool {
	if s.Reason == harness.ReasonFollowUp || s.Reason == harness.ReasonStop {
		return true
	}
	for _, step := range s.Steps {
		if retryDictation && step.Tool == screenTool && step.Dictation && step.Done && step.Failed && !step.Denied {
			continue
		}
		if step.NeedsReview() {
			return true
		}
	}
	return false
}

func taskReviewRecovery(translator *i18n.Translator, task *taskViewState, in taskStateInput) {
	s := in.Snapshot
	if s.State != harness.Failed && s.State != harness.Stopped && s.State != taskInterrupted {
		return
	}
	if e := in.mailEdit; e != nil && e.recovered {
		local := *e
		task.Result = &taskResult{Kind: "mail", Mail: &local.draft, edit: &local}
		task.Note = strings.TrimSpace(task.Note + " " + translator.T("Your edited draft is still here. The edits were not sent to the task model."))
	}
	if in.MissingSource && !taskNeedsReview(s, in.RetryDictation) {
		task.CanContinue = false
		task.Note = strings.TrimSpace(task.Note + " " + translator.T("Add the files or selected text again and repeat your request."))
		if task.Problem != nil && task.Problem.Action == taskFixContinue {
			task.Problem.Button = translator.T("Add source again")
		}
		return
	}
	if !taskNeedsReview(s, in.RetryDictation) && in.mailEdit == nil {
		return
	}
	task.CanContinue = false
	note := translator.T("Check what already happened before trying again. Sending or submitting twice can create duplicates. Add instructions to continue.")
	if in.MissingSource {
		note += " " + translator.T("If you continue, add the files or selected text again.")
	}
	task.Note = strings.TrimSpace(task.Note + " " + note)
	if task.Problem != nil && task.Problem.Action == taskFixContinue {
		task.Problem.Button = translator.T("Review before retrying")
	}
}
