package harness

import (
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"syscall"
)

// Back up an existing file only after the user approves the edit, before
// the SDK can change it. Never delegate a second command for the copy.
func backupApproved(dir string, step Step) error {
	if step.Tool != "edit" && step.Tool != "write" {
		return nil
	}
	var arg struct {
		Path string `json:"file_path"`
	}
	if err := json.Unmarshal([]byte(step.Input), &arg); err != nil {
		return err
	}
	if !filepath.IsAbs(arg.Path) || filepath.Clean(arg.Path) != arg.Path {
		return fmt.Errorf("expected an absolute file path")
	}
	src, err := os.OpenFile(arg.Path, os.O_RDONLY|syscall.O_NOFOLLOW|syscall.O_NONBLOCK, 0)
	if errors.Is(err, os.ErrNotExist) && step.Tool == "write" {
		return nil
	}
	if err != nil {
		return err
	}
	defer src.Close()
	info, err := src.Stat()
	if err != nil {
		return err
	}
	if !info.Mode().IsRegular() {
		return fmt.Errorf("can only back up regular files")
	}
	root, err := os.OpenRoot(dir)
	if err != nil {
		return err
	}
	defer root.Close()
	if err := root.Mkdir(".trash", 0700); err != nil && !errors.Is(err, os.ErrExist) {
		return err
	}
	folder := filepath.Join(".trash", rand.Text())
	if err := root.Mkdir(folder, 0700); err != nil {
		return err
	}
	name := filepath.Join(folder, filepath.Base(arg.Path))
	dst, err := root.OpenFile(name, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
	if err != nil {
		return errors.Join(err, root.Remove(folder))
	}
	_, err = io.CopyN(dst, src, info.Size())
	if err = errors.Join(err, dst.Close()); err != nil {
		return errors.Join(err, root.Remove(name), root.Remove(folder))
	}
	return nil
}
