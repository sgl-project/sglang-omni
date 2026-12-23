package main

import (
	"cmp"
	"context"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/sgl-project/sglang-omni/Voxt/internal/foldersnap"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// Keep identity only for this session. Saved task text and old paths are
// never sufficient to make a file runnable.
type taskExecutable struct {
	full, display   string
	info            os.FileInfo
	script, preview string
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
			script := readTaskScript(full)
			preview := script
			if lines := strings.SplitN(script, "\n", 7); len(lines) > 6 {
				preview = strings.Join(lines[:6], "\n") + "…"
			}
			if chars := []rune(preview); len(chars) > 400 {
				preview = string(chars[:400]) + "…"
			}
			if runs == nil {
				runs = make(map[string]*taskExecutable)
			}
			runs[path] = &taskExecutable{full, strconv.Quote(full), info, script, preview}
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

func readTaskScript(full string) string {
	f, err := os.Open(full)
	if err != nil {
		return ""
	}
	defer f.Close()
	const limit = 256 << 10
	data, err := io.ReadAll(io.LimitReader(f, limit+1))
	if err != nil || len(data) > limit || !utf8.Valid(data) || strings.ContainsRune(string(data), 0) || !strings.HasPrefix(string(data), "#!") {
		return ""
	}
	return string(data)
}

func (a *app) stopTaskFile(id string) {
	if item := a.task(id); item != nil && item.cancelLaunch != nil {
		item.cancelLaunch()
	}
}

func launchTaskExecutable(ctx context.Context, full, script string) error {
	// Execute only the bytes that supplied the preview, even if the path is replaced.
	dir, err := os.MkdirTemp("", "voxt-run-*")
	if err != nil {
		return err
	}
	defer os.RemoveAll(dir)
	copyPath := filepath.Join(dir, filepath.Base(full))
	if err := os.WriteFile(copyPath, []byte(script), 0700); err != nil {
		return err
	}
	cmd := exec.CommandContext(ctx, copyPath)
	taskProcessGroup(cmd)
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
	if item == nil || item.snap.State.Busy() || target == nil || target.script == "" || item.executables[path] != target || !slices.ContainsFunc(item.files, func(f foldersnap.Change) bool {
		return f.Kind != foldersnap.Deleted && cmp.Or(f.To, f.Path) == path
	}) {
		return
	}
	if item.launching != nil {
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	done := make(chan struct{})
	item.launching, item.cancelLaunch, item.launchDone = target, cancel, done
	a.async(func() {
		defer cancel()
		info := executableInfo(target.full)
		message := i18n.T("The file changed. Check it in Finder before running it.")
		if info != nil && os.SameFile(info, target.info) && info.Mode() == target.info.Mode() && info.Size() == target.info.Size() && info.ModTime().Equal(target.info.ModTime()) && readTaskScript(target.full) == target.script {
			message = i18n.T("Program finished.")
			if err := launchTaskExecutable(ctx, target.full, target.script); err != nil {
				message = i18n.T("Program failed: %s", err.Error())
			}
		}
		switch ctx.Err() {
		case context.Canceled:
			message = i18n.T("Program stopped.")
		case context.DeadlineExceeded:
			message = i18n.T("Program stopped after 5 minutes.")
		}
		close(done)
		a.post(func() {
			item.launching, item.cancelLaunch, item.launchDone = nil, nil, nil
			if a.task(id) == item {
				a.toast(message)
			}
		})
	})
}
