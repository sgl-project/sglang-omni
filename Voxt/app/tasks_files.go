package main

// The files a task's turn changed, for its card: its folder is looked at
// before the turn and after it. What a task did outside the folder, and
// in one of more than taskFilesMost files, only its answer tells.

import (
	"os"
	"path/filepath"
	"slices"

	"github.com/sgl-project/sglang-omni/Voxt/internal/foldersnap"
	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
)

// taskFilesMost is how much a folder may hold to be looked at: 10,000 take
// about a tenth of a second.
const taskFilesMost = 10000

// Each turn owns one snapshot. Keep its directory identity even if there
// were too many files to scan, so other turns cannot claim its changes.
type taskFolderScan struct {
	path   string
	root   os.FileInfo
	files  foldersnap.Folder
	shared bool // main thread only
}

func scanTaskFolder(dir string) *taskFolderScan {
	before := &taskFolderScan{path: filepath.Clean(dir)}
	if path, err := filepath.EvalSymlinks(dir); err == nil {
		before.path = path
		before.root, _ = os.Stat(path)
		if before.root != nil && before.root.IsDir() {
			before.files, _ = foldersnap.Look(path, taskFilesMost)
		}
	}
	return before
}

func (s *taskFolderScan) overlaps(other *taskFolderScan) bool {
	if s.root != nil && other.root != nil && os.SameFile(s.root, other.root) {
		return true
	}
	// A parent snapshot includes every descendant directory.
	contains := func(dir, sub string) bool {
		rel, err := filepath.Rel(dir, sub)
		return err == nil && filepath.IsLocal(rel)
	}
	return contains(s.path, other.path) || contains(other.path, s.path)
}

// Only accepted turns can interfere. Direct write and edit steps still
// identify a file task when a shared snapshot cannot establish attribution.
func (a *app) startTaskScan(item *taskItem, scan *taskFolderScan, active []*taskFolderScan) {
	item.before = scan
	if scan == nil {
		return
	}
	for _, other := range active {
		if scan.overlaps(other) {
			scan.shared = true
		}
	}
	for _, other := range a.tasks.items {
		if other == item || other.before == nil || !scan.overlaps(other.before) {
			continue
		}
		if other.snap.State.Busy() {
			scan.shared = true
			other.before.shared = true
		} else {
			// Its final scan may still be reading as this turn starts.
			other.before = nil
		}
	}
}

// taskFolderChanged finds what item's turn, which is over, changed.
func (a *app) taskFolderChanged(item *taskItem) {
	turn, before := item.snap.Started, item.before
	if before == nil || before.shared || before.files == nil {
		item.before = nil
		return
	}
	a.async(func() {
		now, err := foldersnap.Look(before.path, taskFilesMost)
		root, statErr := os.Stat(item.dir)
		valid := err == nil && statErr == nil && os.SameFile(before.root, root)
		var files []foldersnap.Change
		if valid {
			files = foldersnap.Diff(before.files, now)
		}
		a.post(func() {
			if item.before != before || !item.snap.Started.Equal(turn) {
				return
			}
			item.before = nil
			if !valid {
				return
			}
			item.files = files
			// A snapshot compares metadata inside this folder only. Never
			// infer a successful or failed write from the answer or tool name.
			item.noDiff = len(files) == 0 && taskGives(item.snap) && len(item.snap.Steps) > 0
			a.saveTasks()
		})
	})
}

// showTaskFile shows, in Finder, a file of the folder of task id.
func (a *app) showTaskFile(id, path string) {
	if item := a.task(id); item != nil && filepath.IsLocal(filepath.FromSlash(path)) {
		revealInFinder(filepath.Join(item.dir, filepath.FromSlash(path)))
	}
}

// reports tells whether item's answer only says what its last turn did to
// files ("I made todo.txt"), which nobody wants in what they write, nor a
// command it mentions ("to stop it: kill 2257"). The steps know of a file
// outside the folder, and before the folder is looked at.
func (item *taskItem) reports() bool {
	// A concurrent save in Finder does not turn a text reply into a file report.
	// Older checkpoints and unreported commands can lack step data.
	if len(item.snap.Steps) == 0 {
		return len(item.files) > 0 && taskGives(item.snap)
	}
	wrote := slices.ContainsFunc(item.snap.Steps, func(s harness.Step) bool {
		switch s.Tool {
		case "write", "edit", "apply_patch":
			return !s.Failed
		case "read", "glob", "grep":
			return false
		}
		return len(item.files) > 0
	})
	return wrote && taskGives(item.snap)
}
