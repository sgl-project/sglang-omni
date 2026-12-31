package harness

import (
	"archive/zip"
	"context"
	"crypto/sha256"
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

	"github.com/sgl-project/sglang-omni/Voxt/internal/foldersnap"
)

// A shell, script or patch can change several files without using an edit
// tool. Take one snapshot before giving dsh the request. Keep it outside
// the task folder so removing that folder does not remove the backup.
func (s *Session) saveFolder(dest string) error {
	dir := s.cfg.Dir
	if err := checkBackupPath(dir, true); err != nil {
		return err
	}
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
	if err := tryLock(out); err != nil {
		return errors.Join(err, out.Close())
	}
	folder, err := source.Stat(".")
	if err != nil {
		return errors.Join(err, out.Close())
	}
	foldersnap.KeepIdentity(folder)
	digest := sha256.New()
	archive := zip.NewWriter(io.MultiWriter(out, digest))
	err = archiveFolder(source, archive, stopped)
	if err = errors.Join(err, archive.Close(), out.Sync(), out.Close()); err != nil {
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
	file := filepath.Join(dest, stamp+"-"+id+".zip")
	if err := os.Rename(out.Name(), file); err != nil {
		return err
	}
	s.update(func(now *Snapshot) {
		now.Backup = &foldersnap.Archive{Path: file, SHA256: [32]byte(digest.Sum(nil)), Folder: folder}
	})
	return nil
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
	if err != nil || !info.Mode().IsRegular() || !modeIs(path, info, 0600) || !info.ModTime().Before(before) || info.Size() < 4 {
		return err
	}
	if !singleLink(path, info) || !ownedByMe(path, info) {
		return nil
	}
	f, err := os.OpenFile(path, readNoFollow, 0)
	if err != nil {
		return err
	}
	defer f.Close()
	if err := tryLock(f); err != nil {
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
	// Windows removes no file that is open, this one included.
	if err := f.Close(); err != nil {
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
		resolved, err := foldersnap.RealPath(path)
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
func archiveFolder(root *os.Root, archive *zip.Writer, stopped func() bool) error {
	const maxEntries = 10000
	var remaining int64 = 256 << 20
	count := 0
	return fs.WalkDir(root.FS(), ".", func(path string, entry fs.DirEntry, err error) error {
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
		src, err := root.OpenFile(path, readNoFollow, 0)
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
}
