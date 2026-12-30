//go:build !windows

package foldersnap

import "path/filepath"

// RealPath is path with every link resolved.
func RealPath(path string) (string, error) { return filepath.EvalSymlinks(path) }

// SamePath reports whether a and b name the same path, as the system
// compares names.
func SamePath(a, b string) bool { return a == b }
