package main

// The files a task's turn changed, for its card: its folder is looked at
// before the turn and after it. What a task did outside the folder, and
// in one of more than taskFilesMost files, only its answer tells.

import (
	"path/filepath"

	"github.com/sgl-project/sglang-omni/Voxt/internal/foldersnap"
)

// taskFilesMost is how much a folder may hold to be looked at: 10,000 take
// about a tenth of a second.
const taskFilesMost = 10000

// taskFolderChanged finds what item's turn, which is over, changed.
func (a *app) taskFolderChanged(item *taskItem) {
	turn, before := item.snap.Started, item.before
	if before == nil {
		return
	}
	a.async(func() {
		now, err := foldersnap.Look(item.dir, taskFilesMost)
		if err != nil {
			return
		}
		files := foldersnap.Diff(before, now)
		a.post(func() {
			if item.snap.Started.Equal(turn) { // not the next turn's yet
				item.files = files
				a.saveTasks()
			}
		})
	})
}

// showTaskFile shows, in Finder, a file of the folder of task id.
func (a *app) showTaskFile(id, path string) {
	if item := a.task(id); item != nil && filepath.IsLocal(filepath.FromSlash(path)) {
		revealInFinder(filepath.Join(item.dir, filepath.FromSlash(path)))
	}
}
