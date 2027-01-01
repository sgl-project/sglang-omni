//go:build !windows

package harness

import (
	"io/fs"
	"os"
	"os/exec"
	"syscall"
)

// The Mac's commands, and Homebrew's, which an app opened from the Finder
// does not have in its PATH.
const (
	defaultPath = "/usr/bin:/bin:/usr/sbin:/sbin"
	morePath    = ":/opt/homebrew/bin:/usr/local/bin"
)

// systemEnv is what a program needs of the environment besides needed.
var systemEnv []string

const readNoFollow = os.O_RDONLY | syscall.O_NOFOLLOW | syscall.O_NONBLOCK

func ownedByMe(_ string, info fs.FileInfo) bool {
	return int(info.Sys().(*syscall.Stat_t).Uid) == os.Geteuid()
}

func singleLink(_ string, info fs.FileInfo) bool {
	st, ok := info.Sys().(*syscall.Stat_t)
	return ok && st.Nlink == 1
}

func inode(_ string, info fs.FileInfo) uint64 { return uint64(info.Sys().(*syscall.Stat_t).Ino) }

// closedTo reports that the bits others are clear.
func closedTo(_ string, info fs.FileInfo, others fs.FileMode) bool {
	return info.Mode().Perm()&others == 0
}

// modeIs compares the mode, but for a folder's type bit.
func modeIs(_ string, info fs.FileInfo, want fs.FileMode) bool {
	return info.Mode()&^fs.ModeDir == want
}

// unlockToRemove keeps the lock: a Unix file can be removed while open.
func unlockToRemove(*os.File) {}

func tryLock(f *os.File) error { return syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB) }

func newSession() *syscall.SysProcAttr { return &syscall.SysProcAttr{Setsid: true} }

// adopt has nothing to do: Setsid made the session.
func adopt(*exec.Cmd) error { return nil }

func forget(int) {}

func signalGroup(pid int, sig syscall.Signal) error { return syscall.Kill(-pid, sig) }

func signal(pid int, sig syscall.Signal) error { return syscall.Kill(pid, sig) }

// closeToRemove keeps root open: a Unix folder can be removed while open.
func closeToRemove(*os.Root) {}

func openDrive(string) (string, func()) { return "", func() {} }
