package main

import (
	"strconv"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

type undoLocalUI struct {
	task  string
	turn  time.Time
	start int
	file  undoFileViewState
}

func taskUndoBlock(c *ui.Context, task *taskViewState, actions tasksActions, local *undoLocalUI) {
	if task.UndoMessage != "" {
		ui.Text(c, task.UndoMessage).FontSize(12.5)
		if task.SavedFile != "" && linkButton(c.Key("saved-file"), i18n.T("Show the file set aside")).Clicked() {
			actions.showTaskFile(task.ID, task.SavedFile)
		}
	}
	if len(task.Undo) == 0 {
		return
	}
	turn := task.Undo[0].turn
	open := local.task == task.ID && local.turn.Equal(turn)
	title := i18n.T("Undo file changes…")
	if open {
		title = i18n.T("Close undo")
	}
	if linkButton(c.Key("undo-files"), title).AlignSelf(ui.Start).Clicked() {
		*local = undoLocalUI{}
		if !open {
			local.task, local.turn = task.ID, turn
		}
		return
	}
	if !open {
		return
	}
	if file := local.file; file.Name != "" {
		prompt := i18n.T("Restore %s from the backup? The current copy will move to .trash.", file.Name)
		switch file.Kind {
		case "new":
			prompt = i18n.T("Move %s to .trash?", file.Name)
		case "deleted":
			prompt = i18n.T("Restore %s from the backup?", file.Name)
		}
		ui.Text(c, prompt).FontSize(13)
		ui.Row(c.Key("undo-confirm")).Gap(8).Children(func() {
			if ui.Button(c.Key("cancel"), i18n.T("Cancel")).Clicked() {
				local.file = undoFileViewState{}
			}
			if ui.Button(c.Key("undo"), i18n.T("Undo")).Clicked() {
				*local = undoLocalUI{}
				actions.undoTaskFile(task.ID, file)
			}
		})
		return
	}
	ui.Text(c, i18n.T("Choose one file. This list can include changes from other apps.")).FontSize(12)
	if local.start >= len(task.Undo) {
		local.start = 0
	}
	end := min(local.start+taskFilesMax, len(task.Undo))
	for i := local.start; i < end; i++ {
		file := task.Undo[i]
		label := taskFileKind(file.Kind) + " · " + file.Name
		if linkButton(c.Key("undo-file-"+strconv.Itoa(i)), label).Clicked() {
			local.file = file
		}
	}
	if len(task.Undo) > taskFilesMax && linkButton(c.Key("undo-next"), i18n.T("Next files")).Clicked() {
		local.start = end % len(task.Undo)
	}
}
