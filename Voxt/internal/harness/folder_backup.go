package harness

import (
	"archive/zip"
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"time"
)

// A shell, script or patch can change several files without using an edit
// tool. Take one snapshot before giving dsh the request. Keep it outside
// the task folder so removing that folder does not remove the backup.
func (s *Session) saveFolder(dest string) error {
	dir := s.cfg.Dir
	stopped := func() bool {
		s.mu.Lock()
		defer s.mu.Unlock()
		return s.snap.State == Stopping
	}
	source, err := os.OpenRoot(dir)
	if err != nil {
		return err
	}
	defer source.Close()
	home, err := os.UserHomeDir()
	if err != nil {
		return err
	}
	if err := separateFolders(source, home); err != nil {
		return errors.New("choose a task folder that does not include your home directory")
	}
	if err := separateFolders(source, dest); err != nil {
		return err
	}
	if err := os.MkdirAll(dest, 0700); err != nil {
		return err
	}
	if err := separateFolders(source, dest); err != nil {
		return err
	}
	out, err := os.CreateTemp(dest, ".partial-")
	if err != nil {
		return err
	}
	defer os.Remove(out.Name())
	archive := zip.NewWriter(out)
	count, err := archiveFolder(source, archive, stopped)
	if err = errors.Join(err, archive.Close(), out.Sync(), out.Close()); err != nil || count == 0 {
		return err
	}
	if stopped() {
		return context.Canceled
	}
	if err := checkBackupSpace(dest); err != nil {
		return err
	}
	stamp := time.Now().Format("2006-01-02 15-04-05")
	id := strings.TrimPrefix(filepath.Base(out.Name()), ".partial-")
	return os.Rename(out.Name(), filepath.Join(dest, stamp+"-"+id+".zip"))
}

// Count the pending archive too. Never delete an older backup to make room.
func checkBackupSpace(dir string) error {
	files, err := os.ReadDir(dir)
	if err != nil {
		return err
	}
	var left int64 = 1 << 30
	for _, file := range files {
		if !strings.HasSuffix(file.Name(), ".zip") && !strings.HasPrefix(file.Name(), ".partial-") {
			continue
		}
		info, err := file.Info()
		if err != nil {
			return err
		}
		left -= info.Size()
		if left < 0 {
			return errors.New("move older backups out of the backup folder to stay within 1 GiB")
		}
	}
	return nil
}

// Resolve the nearest existing parent before creating any directory.
// SameFile also catches case aliases on the Mac.
func separateFolders(source *os.Root, dest string) error {
	root, err := source.Stat(".")
	if err != nil {
		return err
	}
	path, err := filepath.Abs(dest)
	if err != nil {
		return err
	}
	for {
		resolved, err := filepath.EvalSymlinks(path)
		if err == nil {
			path = resolved
			break
		}
		if !errors.Is(err, fs.ErrNotExist) || path == filepath.Dir(path) {
			return err
		}
		path = filepath.Dir(path)
	}
	for {
		info, err := os.Stat(path)
		if err != nil {
			return err
		}
		if os.SameFile(root, info) {
			return errors.New("choose a backup location outside the task folder")
		}
		if filepath.Dir(path) == path {
			return nil
		}
		path = filepath.Dir(path)
	}
}

// Refuse incomplete archives. Never follow a link out of the folder or
// wait on a named pipe. Use Store to avoid delaying each request on compression.
func archiveFolder(root *os.Root, archive *zip.Writer, stopped func() bool) (int, error) {
	const maxEntries = 10000
	var remaining int64 = 256 << 20
	count := 0
	err := fs.WalkDir(root.FS(), ".", func(path string, entry fs.DirEntry, err error) error {
		if err != nil || path == "." {
			return err
		}
		if stopped() {
			return context.Canceled
		}
		if path == ".trash" && entry.IsDir() {
			return fs.SkipDir
		}
		count++
		if count > maxEntries {
			return errors.New("more than 10000 entries in the task folder")
		}
		info, err := entry.Info()
		if err != nil {
			return err
		}
		header, err := zip.FileInfoHeader(info)
		if err != nil {
			return err
		}
		header.Name = path
		if info.IsDir() {
			header.Name += "/"
			_, err = archive.CreateHeader(header)
			return err
		}
		if !info.Mode().IsRegular() || info.Size() > remaining {
			return errors.New("task folder contains links or special files, or exceeds 256 MiB")
		}
		src, err := root.OpenFile(path, os.O_RDONLY|syscall.O_NOFOLLOW|syscall.O_NONBLOCK, 0)
		if err != nil {
			return err
		}
		defer src.Close()
		dst, err := archive.CreateHeader(header)
		if err != nil {
			return err
		}
		if _, err = io.CopyN(dst, src, info.Size()); err != nil {
			return err
		}
		after, err := src.Stat()
		if err != nil {
			return err
		}
		if !os.SameFile(info, after) || info.Size() != after.Size() || !info.ModTime().Equal(after.ModTime()) {
			return fmt.Errorf("file changed during backup: %s", path)
		}
		remaining -= info.Size()
		return nil
	})
	return count, err
}
