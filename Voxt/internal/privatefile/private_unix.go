//go:build !windows

// Package privatefile creates and verifies private staging paths for exports
// and temporary application endpoints.
package privatefile

import (
	"errors"
	"os"
)

// TempDir creates a fresh directory accessible only by the current user.
func TempDir(parent, prefix string) (string, error) { return os.MkdirTemp(parent, prefix) }

// Seal restricts a newly created regular file before it leaves its staging directory.
func Seal(path string) error {
	if err := os.Chmod(path, 0o600); err != nil {
		return err
	}
	return Check(path)
}

// Check verifies the system's access settings on the staged path.
func Check(path string) error {
	info, err := os.Lstat(path)
	if err != nil {
		return err
	}
	if info.Mode()&os.ModeSymlink != 0 || info.Mode().Perm()&0o077 != 0 {
		return errors.New("private mode could not be verified")
	}
	return nil
}
