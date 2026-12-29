package main

// The files a task's turn changed, for its card: its folder is looked at
// before the turn and after it. What a task did outside the folder, and
// in one of more than taskFilesMost files, only its answer tells.

import (
	"cmp"
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/egoist/mygo"

	"github.com/sgl-project/sglang-omni/Voxt/internal/foldersnap"
	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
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
	if path, err := foldersnap.ResolvePath(dir); err == nil {
		before.path = path
		// os.Stat on Windows can resolve a directory ID lazily, after a
		// replacement. File.Stat captures the ID while this handle is open.
		if root, err := os.Open(path); err == nil {
			before.root, _ = root.Stat()
			root.Close()
		}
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
	item.images = nil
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
	dir := item.dir
	preview := dir != "" && dir == a.prefs.Features.TaskDir && taskGives(item.snap) && !turn.IsZero()
	archive, steps := item.snap.Backup, item.snap.Steps
	if before == nil || before.shared || before.files == nil {
		item.before = nil
		return
	}
	a.async(func() {
		var pins taskImagePins
		if preview {
			pins = pinTaskImages(dir, before.root, steps)
			defer pins.close()
		}
		now, err := foldersnap.Look(before.path, taskFilesMost)
		root, statErr := os.Stat(dir)
		valid := err == nil && statErr == nil && os.SameFile(before.root, root)
		var files []foldersnap.Change
		var undo taskUndo
		var finderOnly map[string]bool
		var images *taskImageSet
		if valid {
			files = foldersnap.Diff(before.files, now)
			images, files = pins.changed(dir, turn, before, now, files)
			finderOnly = taskFinderOnly(before.path, files, images)
			if archive != nil && len(files) != 0 {
				choices := foldersnap.UndoFiles(before.path, archive, before.files, now)
				undo = undoChoices(turn, undoTargets(dir, before.path, steps, choices))
			}
		}
		a.post(func() {
			if item.before != before || item.dir != dir || !item.snap.Started.Equal(turn) {
				return
			}
			item.before = nil
			if !valid {
				return
			}
			item.files, item.undo, item.finderOnly = files, undo, finderOnly
			if dir == a.prefs.Features.TaskDir {
				item.images = images
			}
			for path := range taskLocalPaths(item.dir, a.homeDir, files) {
				if !finderOnly[path] {
					a.requestTaskPreview(item.id, path, false)
				}
			}
			if !item.private {
				for _, file := range files[:min(taskFilesMax, len(files))] {
					path := cmp.Or(file.To, file.Path)
					if file.Kind != "deleted" && taskLocalVideo(path) && !finderOnly[path] {
						a.loadTaskLocalCover(item.id, path)
					}
				}
			}
			// A snapshot compares metadata inside this folder only. Never
			// infer a successful or failed write from the answer or tool name.
			item.noDiff = len(files) == 0 && taskGives(item.snap) &&
				slices.ContainsFunc(item.snap.Steps, func(step harness.Step) bool {
					// A refused write already has its own explicit outcome.
					return !step.Denied || (step.Tool != "write" && step.Tool != "edit")
				})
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
			return !s.Failed && !s.Denied
		case "read", "read_image", "glob", "grep":
			return false
		}
		return len(item.files) > 0
	})
	return wrote && taskGives(item.snap)
}

// Reveal the saved copies in Finder without overwriting the user's latest edits.
func (a *app) showTaskVersions(id string) {
	item := a.task(id)
	if item == nil || !item.snap.HasVersions {
		return
	}
	home, session := a.taskHome(), item.snap.ID
	a.async(func() {
		dir, err := harness.VersionDir(home, session)
		a.post(func() {
			if a.task(id) != item || item.snap.ID != session {
				return
			}
			if err != nil {
				a.toast(i18n.T("Could not open the backup folder."))
				return
			}
			revealInFinder(dir)
		})
	})
}

// A directory comparison can include edits from outside Voxt. A direct
// write or edit names its target. Shell commands and patches can change
// several paths, so those keep the existing per-file confirmation.
func undoTargets(dir, resolved string, steps []harness.Step, files []foldersnap.Undo) []foldersnap.Undo {
	paths := make(map[string]bool)
	for _, step := range steps {
		if !step.Done || step.Failed || step.Denied {
			continue
		}
		switch step.Tool {
		case "bash", "apply_patch":
			return files
		case "write", "edit":
			var arg struct {
				Path string `json:"file_path"`
			}
			if json.Unmarshal([]byte(step.Input), &arg) != nil || arg.Path == "" {
				continue
			}
			if filepath.IsLocal(arg.Path) {
				paths[filepath.ToSlash(filepath.Clean(arg.Path))] = true
				continue
			}
			for _, root := range []string{dir, resolved} {
				if rel, err := filepath.Rel(root, arg.Path); err == nil && filepath.IsLocal(rel) {
					paths[filepath.ToSlash(rel)] = true
				}
			}
		}
	}
	return slices.DeleteFunc(files, func(file foldersnap.Undo) bool { return !paths[file.Path] })
}

// Only regular documents get an Open action or automatic preview. Check
// again on click because a file can change after the scan.
func taskFinderOnly(root string, files []foldersnap.Change, images *taskImageSet) map[string]bool {
	hidden := make(map[string]bool)
	for _, file := range files[:min(len(files), taskFilesMax)] {
		path := cmp.Or(file.To, file.Path)
		if file.Kind == foldersnap.Deleted {
			continue
		}
		if taskDocumentPreview(path) && !images.allows(path) {
			hidden[path] = true
			continue
		}
		if images != nil && images.allows(path) {
			continue // already verified on a handle, do not follow a name again
		}
		if !filepath.IsLocal(path) {
			hidden[path] = true
			continue
		}
		full := filepath.Join(root, filepath.FromSlash(path))
		resolved, err := foldersnap.ResolvePath(full)
		info, statErr := os.Lstat(full)
		if err != nil || statErr != nil || resolved != full || !taskOpenable(path, info) {
			hidden[path] = true
		}
	}
	return hidden
}

func taskOpenable(path string, info os.FileInfo) bool {
	return info.Mode().IsRegular() && info.Mode().Perm()&0111 == 0 &&
		!strings.EqualFold(filepath.Ext(path), ".command") && taskDocumentPath(path)
}

var openTaskDocument = mygo.Shell.OpenPath

func (a *app) copyTaskFilePath(id, path string, nameOnly bool) {
	item := a.task(id)
	if item == nil || !filepath.IsLocal(filepath.FromSlash(path)) {
		return
	}
	full := filepath.Join(item.dir, filepath.FromSlash(path))
	if nameOnly {
		full = filepath.Base(full)
	}
	a.copyFeatureText(full)
}

// Only open a file from the current change list. A reply can mention any
// path, and a saved entry may have been replaced since the folder scan.
func (a *app) openTaskFile(id, path string) {
	item := a.task(id)
	if item == nil || !filepath.IsLocal(filepath.FromSlash(path)) || !slices.ContainsFunc(item.files, func(f foldersnap.Change) bool {
		return f.Kind != "deleted" && cmp.Or(f.To, f.Path) == path
	}) {
		return
	}
	dir := item.dir
	a.async(func() {
		full := filepath.Join(dir, filepath.FromSlash(path))
		root, rootErr := foldersnap.ResolvePath(dir)
		resolved, err := foldersnap.ResolvePath(full)
		info, statErr := os.Lstat(full)
		a.post(func() {
			if a.task(id) != item {
				return
			}
			if err != nil || rootErr != nil || statErr != nil {
				a.toast(i18n.T("Could not open this file."))
				return
			}
			// Reveal executables, application bundles and redirected paths
			// instead of launching them from a task result.
			if resolved != filepath.Join(root, filepath.FromSlash(path)) || !taskOpenable(path, info) {
				revealInFinder(full)
				return
			}
			if err := openTaskDocument(full); err != nil {
				a.toast(i18n.T("Could not open this file."))
			}
		})
	})
}

// showTaskFolder shows the folder a task works in, where its files are.
func (a *app) showTaskFolder(id string) {
	if item := a.task(id); item != nil {
		revealInFinder(item.dir)
	}
}
