package main

import (
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// A tool can complete externally before its response arrives. In particular,
// a failed click or a tool call missing its saved input is not proof that a
// submission failed. Require new instructions rather than replaying a turn.
func taskNeedsReview(s harness.Snapshot) bool {
	for _, step := range s.Steps {
		switch step.Tool {
		case "read", "read_image", "glob", "grep", "web_search", "job_list", "job_output", "edit", "write", "apply_patch", "present":
			continue
		case "voxt_browser", "voxt_computer":
			if stepArgs(step).Action == "read" {
				continue
			}
		}
		return true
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
	if !taskNeedsReview(s) && in.mailEdit == nil {
		return
	}
	task.CanContinue = false
	note := translator.T("Check what already happened before trying again. Sending or submitting twice can create duplicates. Add instructions to continue.")
	task.Note = strings.TrimSpace(task.Note + " " + note)
	if task.Problem != nil && task.Problem.Action == taskFixContinue {
		task.Problem.Button = translator.T("Review before retrying")
	}
}
