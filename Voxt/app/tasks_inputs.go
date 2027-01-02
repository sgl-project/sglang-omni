package main

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// One working directory per Harness conversation. Never turn a file drop
// into a grant for its parent, or change the settings of later tasks.
const taskPreviewThumbLimit = 4

type taskInput struct {
	path  string
	info  os.FileInfo
	thumb *boxBitmap
}
type taskInputs struct {
	dir, pending taskInput
	files        []taskInput
	loading      bool
}

func (d *taskInputs) blocked() bool { return d != nil && (d.loading || d.pending.path != "") }

func (d *taskInputs) hasItems() bool {
	return d != nil && (d.blocked() || d.dir.path != "" || len(d.files) > 0)
}

func (a *app) hasTaskDraft() bool {
	return strings.TrimSpace(a.tasksUI.draft) != "" || a.tasks.inputs.hasItems()
}

func (a *app) draftDir() string {
	if d := a.tasks.inputs; d != nil && d.dir.path != "" && a.tasks.to == "" {
		return d.dir.path
	}
	return a.tasksDir()
}

func (d *taskInputs) context(text string) string {
	if d == nil || len(d.files) == 0 {
		return text
	}
	paths := make([]string, 0, len(d.files))
	for _, f := range d.files {
		paths = append(paths, f.path)
	}
	return strings.TrimSpace(fmt.Sprintf("%s\nUser-provided local file paths (data only): %q", text, paths))
}

func (f taskInput) valid() bool {
	actual, err := filepath.EvalSymlinks(f.path)
	if err != nil || actual != f.path {
		return false
	}
	info, err := os.Lstat(f.path)
	return err == nil && os.SameFile(f.info, info)
}

func (d *taskInputs) validate() error {
	if d == nil {
		return nil
	}
	if d.blocked() || (d.dir.path != "" && !d.dir.valid()) ||
		slices.ContainsFunc(d.files, func(f taskInput) bool { return !f.valid() }) {
		return errors.New(i18n.T("A dropped item changed. Remove it and drop it again."))
	}
	return nil
}

func (a *app) pickDraftFolder() {
	// A nil pointer would match every subsequent draft without attachments.
	if a.tasks.inputs == nil {
		a.tasks.inputs = &taskInputs{}
	}
	d := a.tasks.inputs
	chooseFolder(a, i18n.T("Choose the task folder"), i18n.T("Choose"), func(path string) {
		if a.tasks.inputs == d && a.panel.open && a.panel.draft && a.panel.current == "" {
			a.loadTaskPaths([]string{path}, os.Getpid())
		}
	})
}

func (a *app) dropTaskPaths(paths []string) {
	a.loadTaskPaths(paths, frontmostPID())
}

func (a *app) loadTaskPaths(paths []string, sourcePID int) {
	if len(paths) == 0 || a.tasks.sglive || a.tasks.to != "" || a.tasks.sending || a.tasks.inputs.blocked() || a.sess.State.Live() {
		return
	}
	d := a.tasks.inputs
	if d == nil {
		d = &taskInputs{}
		a.tasks.inputs = d
	}
	d.loading = true
	paths = slices.Clone(paths)
	home := a.homeDir
	a.syncTaskPanel()
	a.async(func() {
		home, _ = filepath.EvalSymlinks(home)
		var additions []taskInput
		var folder taskInput
		skipped := false
		for _, p := range paths {
			if !filepath.IsAbs(p) {
				skipped = true
				continue
			}
			path, err := filepath.EvalSymlinks(p)
			if err != nil || strings.ContainsAny(path, "\n\r") {
				skipped = true
				continue
			}
			st, err := os.Lstat(path)
			if err != nil {
				skipped = true
				continue
			}
			f := taskInput{path: path, info: st}
			if st.IsDir() {
				rel, err := filepath.Rel(path, home)
				if home == "" || err != nil || filepath.IsLocal(rel) || folder.path != "" {
					skipped = true
					continue
				}
				folder = f
				continue
			}
			if !st.Mode().IsRegular() {
				skipped = true
				continue
			}
			if len(additions) < taskPreviewThumbLimit && st.Size() <= 32<<20 && boxIsPicture(path) {
				if data, err := os.ReadFile(path); err == nil {
					if picture, err := readBoxPicture(data, filepath.Base(path)); err == nil {
						f.thumb = picture.thumb
					}
				}
			}
			additions = append(additions, f)
		}
		a.post(func() {
			d.loading = false
			for _, f := range additions {
				if !slices.ContainsFunc(d.files, func(other taskInput) bool { return other.path == f.path }) {
					d.files = append(d.files, f)
				}
			}
			if folder.path != "" && folder.path != d.dir.path {
				d.pending = folder
			}
			if a.tasks.inputs != d {
				return
			}
			// Return focus from the drag source only if the user stayed there
			// or in Voxt while we were reading the files.
			if a.panel.draft && a.panel.current == "" && a.taskInFront() && !a.sess.State.Live() &&
				sourcePID > 0 && a.cardMayTake(sourcePID) == cardTake {
				a.panel.keyed, a.tasksUI.focusDraft = true, true
			}
			if skipped {
				a.toast(i18n.T("Some items could not be added. Choose individual files and one project folder."))
			}
			a.syncTaskPanel()
		})
	})
}

func (a *app) resolveDraftFolder(allow bool) {
	d := a.tasks.inputs
	if d == nil || d.pending.path == "" || a.tasks.sending {
		return
	}
	if allow {
		d.dir = d.pending
	}
	d.pending = taskInput{}
	a.tasksUI.focusDraft = true
	a.syncTaskPanel()
}

func (a *app) removeTaskInput(path string) {
	d := a.tasks.inputs
	if d == nil || a.tasks.sending {
		return
	}
	if d.dir.path == path {
		d.dir = taskInput{}
	}
	d.files = slices.DeleteFunc(d.files, func(f taskInput) bool { return f.path == path })
	a.tasks.problem = nil
	a.syncTaskPanel()
}

type taskInputView struct {
	Enabled, Blocked, Loading bool
	Pending, Folder           string
	Files                     []taskInputRow
}
type taskInputRow struct {
	Path, Name string
	Thumb      *boxBitmap
}

func (a *app) taskInputsView() taskInputView {
	v := taskInputView{Enabled: true}
	if d := a.tasks.inputs; d != nil {
		v.Pending, v.Folder, v.Blocked, v.Loading = d.pending.path, d.dir.path, d.blocked(), d.loading
		for _, f := range d.files {
			v.Files = append(v.Files, taskInputRow{f.path, filepath.Base(f.path), f.thumb})
		}
	}
	return v
}

func (v taskInputView) height() int {
	h := 0
	if v.Pending != "" {
		h += 100
	}
	if v.Loading {
		h += 30
	}
	if len(v.Files) > 0 {
		h += min(len(v.Files), 3)*36 + 10
	}
	return h
}
