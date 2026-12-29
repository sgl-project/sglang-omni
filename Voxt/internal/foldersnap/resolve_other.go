//go:build !windows

package foldersnap

import "path/filepath"

// ResolvePath returns the canonical name of an existing file or directory.
func ResolvePath(path string) (string, error) {
	return filepath.EvalSymlinks(path)
}
