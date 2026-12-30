package harness

import (
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"syscall"
	"testing"

	"golang.org/x/sys/windows"
)

var (
	procNtSuspendProcess = ntdll.NewProc("NtSuspendProcess")
)

// unreadable makes a file that another program keeps open for itself
// until os.Remove: Windows has no FIFO in a folder.
func unreadable(t *testing.T, path string) {
	t.Helper()
	name, _ := windows.UTF16PtrFromString(path)
	h, err := windows.CreateFile(name, windows.GENERIC_WRITE, windows.FILE_SHARE_DELETE, nil, windows.CREATE_NEW, windows.FILE_FLAG_DELETE_ON_CLOSE, 0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = windows.CloseHandle(h) })
}

// openToOthers lets other users read dir: an entry for Everyone, as
// chmod 0755 gives them on a Mac.
func openToOthers(t *testing.T, dir string) error {
	t.Helper()
	if out, err := exec.Command("icacls", dir, "/grant", "*S-1-1-0:(RX)").CombinedOutput(); err != nil {
		return fmt.Errorf("icacls: %v: %s", err, out)
	}
	return nil
}

func running(pid int) bool { return signal(pid, 0) == nil }

// suspend stops all threads of pid, as a hung program is, until resume.
func suspend(pid int) error {
	h, err := windows.OpenProcess(windows.PROCESS_SUSPEND_RESUME, false, uint32(pid))
	if err != nil {
		return err
	}
	defer windows.CloseHandle(h)
	if status, _, _ := procNtSuspendProcess.Call(uintptr(h)); status != 0 {
		return syscall.Errno(status)
	}
	return nil
}

func pause(t *testing.T, pid int) { t.Helper(); _ = suspend(pid) }

func resume(t *testing.T, pid int) {
	t.Helper()
	if h, err := windows.OpenProcess(windows.PROCESS_SUSPEND_RESUME, false, uint32(pid)); err == nil {
		_, _, _ = procNtResumeProcess.Call(uintptr(h))
		_ = windows.CloseHandle(h)
	}
}

// isolated reports that pid runs, in the job of the dsh that started it:
// a Windows program cannot leave it.
func isolated(pid, sid int) bool { return sid > 0 && sid != pid }

// symlink makes a link as a user can: a symbolic link needs a privilege
// most users lack, but a junction to a folder needs none, so that is the
// link a folder gets without it. A test that needs a link to a file
// cannot run without the privilege.
func symlink(t *testing.T, target, link string) error {
	t.Helper()
	err := os.Symlink(target, link)
	if !errors.Is(err, windows.ERROR_PRIVILEGE_NOT_HELD) {
		return err
	}
	at := target
	if !filepath.IsAbs(at) {
		at = filepath.Join(filepath.Dir(link), at)
	}
	if info, statErr := os.Stat(at); statErr != nil || !info.IsDir() {
		t.Skip("a link to a file needs the symbolic link privilege (Developer Mode)")
	}
	if out, err := exec.Command("cmd", "/c", "mklink", "/J", link, at).CombinedOutput(); err != nil {
		return fmt.Errorf("junction: %v: %s", err, out)
	}
	return nil
}

// otherMode is a change of mode the user can make: Windows keeps only
// whether a file is read-only.
const otherMode = 0o444
