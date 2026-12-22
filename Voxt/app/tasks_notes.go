package main

import (
	"runtime"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/macx"
)

func (task *taskViewState) canShareNote() bool {
	return runtime.GOOS == "darwin" && task.Tone == toneWait && task.Give != "" &&
		(task.Result == nil || task.Result.edit == nil || !task.Result.edit.editing)
}

func (a *app) shareTaskNote(id, text string) {
	a.presentTaskNote(id, text, macx.ShareNote)
}

func (a *app) presentTaskNote(id, text string, present func(string) bool) {
	// Leave the UI build pass before presenting the system sheet. The
	// task may have advanced while the click was queued.
	a.post(func() {
		item := a.task(id)
		if item == nil || !taskGives(item.snap) || strings.TrimSpace(text) == "" || item.currentAnswer().copyText() != text {
			return
		}
		if !present(text) {
			a.toast(i18n.T("Notes is unavailable. Copy the result and paste it into Notes."))
		}
	})
}
