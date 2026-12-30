//go:build !windows

package harness

import (
	"os"
	"syscall"
	"testing"
)

// unreadable makes a file whose reading never ends: a FIFO.
func unreadable(t *testing.T, path string) {
	t.Helper()
	if err := syscall.Mkfifo(path, 0600); err != nil {
		t.Fatal(err)
	}
}

// openToOthers lets other users read dir.
func openToOthers(t *testing.T, dir string) error { t.Helper(); return os.Chmod(dir, 0755) }

func running(pid int) bool { return syscall.Kill(pid, 0) == nil }

func suspend(pid int) error { return syscall.Kill(pid, syscall.SIGSTOP) }

// pause stops pid as a hung program is, until resume.
func pause(t *testing.T, pid int) { t.Helper(); _ = syscall.Kill(pid, syscall.SIGSTOP) }

func resume(t *testing.T, pid int) { t.Helper(); _ = syscall.Kill(pid, syscall.SIGCONT) }

// isolated reports that pid has left the session of the dsh that started
// it, as a POSIX program can.
func isolated(pid, sid int) bool { return sid == pid }

func symlink(t *testing.T, target, link string) error { t.Helper(); return os.Symlink(target, link) }

// otherMode is a change of mode the user can make: only the owner reads.
const otherMode = 0o600
