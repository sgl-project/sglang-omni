//go:build !windows

package foldersnap

import (
	"io/fs"
	"os"
	"syscall"
)

const readFile = os.O_RDONLY | syscall.O_NOFOLLOW | syscall.O_NONBLOCK

// singleLink says whether the file has no other hard link.
func singleLink(_ *os.File, info fs.FileInfo) bool { return info.Sys().(*syscall.Stat_t).Nlink == 1 }
