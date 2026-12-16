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
	"strconv"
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
	if err := prunePartialBackups(dest, time.Now().Add(-24*time.Hour)); err != nil {
		return err
	}
	out, err := os.CreateTemp(dest, ".partial-")
	if err != nil {
		return err
	}
	defer os.Remove(out.Name())
	// A sleeping Mac can leave even an active writer untouched for days.
	if err := syscall.Flock(int(out.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		return errors.Join(err, out.Close())
	}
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

// A crash releases the writer lock. Only consider private ZIP fragments
// with the exact numeric suffix produced by os.CreateTemp in this folder.
func prunePartialBackups(dir string, before time.Time) error {
	files, err := os.ReadDir(dir)
	if err != nil {
		return err
	}
	for _, file := range files {
		id, ok := strings.CutPrefix(file.Name(), ".partial-")
		if !ok || !file.Type().IsRegular() {
			continue
		}
		n, err := strconv.ParseUint(id, 10, 32)
		if err != nil || strconv.FormatUint(n, 10) != id {
			continue
		}
		err = removePartialBackup(filepath.Join(dir, file.Name()), before)
		if err != nil && !errors.Is(err, os.ErrNotExist) {
			return err
		}
	}
	return nil
}

func removePartialBackup(path string, before time.Time) error {
	info, err := os.Lstat(path)
	if err != nil || info.Mode() != 0600 || !info.ModTime().Before(before) || info.Size() < 4 {
		return err
	}
	st, ok := info.Sys().(*syscall.Stat_t)
	if !ok || st.Nlink != 1 || int(st.Uid) != os.Geteuid() {
		return nil
	}
	f, err := os.OpenFile(path, os.O_RDONLY|syscall.O_NOFOLLOW|syscall.O_NONBLOCK, 0)
	if err != nil {
		return err
	}
	defer f.Close()
	if err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		if errors.Is(err, syscall.EWOULDBLOCK) {
			return nil
		}
		return err
	}
	current, err := f.Stat()
	if err != nil || !os.SameFile(info, current) || !current.ModTime().Before(before) {
		return err
	}
	var first [4]byte
	if _, err := io.ReadFull(f, first[:]); err != nil || string(first[:]) != "PK\x03\x04" {
		return err
	}
	named, err := os.Lstat(path)
	if err != nil || !os.SameFile(current, named) {
		return err
	}
	return os.Remove(path)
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
		if info.Mode()&fs.ModeSymlink != 0 {
			// FileInfoHeader preserves the link mode. A ZIP link's payload is
			// its literal target, even when dangling, cyclic or outside root.
			target, err := root.Readlink(path)
			if err != nil {
				return err
			}
			remaining -= int64(len(target))
			if remaining < 0 {
				return errors.New("task folder exceeds 256 MiB")
			}
			dst, err := archive.CreateHeader(header)
			if err != nil {
				return err
			}
			_, err = io.WriteString(dst, target)
			return err
		}
		if !info.Mode().IsRegular() || info.Size() > remaining {
			return errors.New("task folder contains special files, or exceeds 256 MiB")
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
