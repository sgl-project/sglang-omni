package main

import (
	"cmp"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"

	"github.com/sgl-project/sglang-omni/Voxt/internal/foldersnap"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// Keep identity only for this session. Saved task text and old paths are
// never sufficient to make a file runnable.
type taskExecutable struct {
	full, display string
	info          os.FileInfo
}

func taskExecutables(root string, files []foldersnap.Change) map[string]*taskExecutable {
	var runs map[string]*taskExecutable
	for _, f := range files[:min(len(files), taskFilesMax)] {
		path := cmp.Or(f.To, f.Path)
		if f.Kind == foldersnap.Deleted || !filepath.IsLocal(path) {
			continue
		}
		full := filepath.Join(root, filepath.FromSlash(path))
		if info := executableInfo(full); info != nil {
			if runs == nil {
				runs = make(map[string]*taskExecutable)
			}
			runs[path] = &taskExecutable{full, strconv.Quote(full), info}
		}
	}
	return runs
}

func executableInfo(full string) os.FileInfo {
	info, err := os.Lstat(full)
	if err != nil || !filepath.IsAbs(full) || !info.Mode().IsRegular() || info.Mode().Perm()&0111 == 0 {
		return nil
	}
	if resolved, err := filepath.EvalSymlinks(full); err != nil || resolved != full {
		return nil
	}
	return info
}

func launchTaskExecutable(full string) error {
	cmd := exec.Command(full)
	cmd.Dir = filepath.Dir(full)
	cmd.Env = []string{}
	for _, name := range []string{"HOME", "USER", "PATH", "LANG", "TMPDIR"} {
		if value, ok := os.LookupEnv(name); ok {
			cmd.Env = append(cmd.Env, name+"="+value)
		}
	}
	return cmd.Run()
}

func (a *app) runTaskFile(id, path string, target *taskExecutable) {
	item := a.task(id)
	if item == nil || item.snap.State.Busy() || target == nil || item.executables[path] != target || !slices.ContainsFunc(item.files, func(f foldersnap.Change) bool {
		return f.Kind != foldersnap.Deleted && cmp.Or(f.To, f.Path) == path
	}) {
		return
	}
	if item.launching != nil {
		return
	}
	item.launching = target
	a.async(func() {
		info := executableInfo(target.full)
		message := i18n.T("The file changed. Check it in Finder before running it.")
		if info != nil && os.SameFile(info, target.info) && info.Mode() == target.info.Mode() && info.Size() == target.info.Size() && info.ModTime().Equal(target.info.ModTime()) {
			message = i18n.T("Program finished.")
			if err := launchTaskExecutable(target.full); err != nil {
				message = i18n.T("Program failed: %s", err.Error())
			}
		}
		a.post(func() {
			item.launching = nil
			if a.task(id) == item {
				a.toast(message)
			}
		})
	})
}
