package harness

import (
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"log"
	"os"
	"path/filepath"
	"strings"
	"syscall"
)

const stagePrefix = ".dsh-install-"
const stageMarker = ".voxt-install-v1"

// The lock covers the download, extraction and swap. A copied marker or
// a renamed directory isn't proof that the directory is our scratch space.
func stageIdentity(dir string, info os.FileInfo) string {
	return fmt.Sprintf("%s:%d", filepath.Base(dir), info.Sys().(*syscall.Stat_t).Ino)
}

func markInstall(dir string) (*os.File, error) {
	info, err := os.Lstat(dir)
	if err != nil {
		return nil, err
	}
	lock, err := os.OpenFile(filepath.Join(dir, stageMarker), os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
	if err != nil {
		return nil, err
	}
	if err = syscall.Flock(int(lock.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err == nil {
		_, err = lock.WriteString(stageIdentity(dir, info))
	}
	if err != nil {
		return nil, errors.Join(err, lock.Close())
	}
	return lock, nil
}

// CleanInstallStaging runs before the free-space check on an explicit retry.
// Older unmarked folders, other users' installs and live installs stay put.
func CleanInstallStaging(ctx context.Context, applications, previous string) {
	dir, err := installLocation(applications, previous)
	if err != nil {
		return
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return // No Applications folder on first install.
	}
	for _, entry := range entries {
		if ctx.Err() != nil {
			return
		}
		if entry.IsDir() && strings.HasPrefix(entry.Name(), stagePrefix) {
			cleanInstall(filepath.Join(dir, entry.Name()))
		}
	}
}

func cleanInstall(dir string) {
	root, err := os.OpenRoot(dir)
	if err != nil {
		return
	}
	defer root.Close()
	info, err := root.Stat(".")
	if err != nil || info.Mode().Perm() != 0700 || int(info.Sys().(*syscall.Stat_t).Uid) != os.Geteuid() {
		return
	}
	id := stageIdentity(dir, info)
	marker, err := root.Lstat(stageMarker)
	if err != nil || !marker.Mode().IsRegular() || marker.Size() != int64(len(id)) {
		return
	}
	lock, err := root.OpenFile(stageMarker, os.O_RDONLY|syscall.O_NOFOLLOW|syscall.O_NONBLOCK, 0)
	if err != nil {
		return
	}
	defer lock.Close()
	if syscall.Flock(int(lock.Fd()), syscall.LOCK_EX|syscall.LOCK_NB) != nil {
		return
	}
	data, err := io.ReadAll(io.LimitReader(lock, int64(len(id)+1)))
	if err != nil || string(data) != id {
		return
	}
	entries, err := fs.ReadDir(root.FS(), ".")
	if err != nil {
		return
	}
	for _, entry := range entries {
		switch entry.Name() {
		case stageMarker, "desktop.zip":
			if !entry.Type().IsRegular() {
				return
			}
		case desktopName:
			if !entry.IsDir() {
				return
			}
		default:
			return // Someone is using this folder for something else.
		}
	}
	// Remove only known paths under the open root. Leave the marker for a retry on error.
	for _, name := range []string{desktopName, "desktop.zip", stageMarker} {
		if err := root.RemoveAll(name); err != nil {
			log.Printf("tasks: could not clean installer staging: %v", err)
			return
		}
	}
	if now, err := os.Lstat(dir); err == nil && os.SameFile(now, info) {
		if err := os.Remove(dir); err != nil {
			log.Printf("tasks: could not remove installer directory: %v", err)
		}
	}
}
