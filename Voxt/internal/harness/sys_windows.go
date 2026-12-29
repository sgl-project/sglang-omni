package harness

import (
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"syscall"

	"golang.org/x/sys/windows"

	"github.com/sgl-project/sglang-omni/Voxt/internal/foldersnap"
	"github.com/sgl-project/sglang-omni/Voxt/internal/privatefile"
)

// POSIX-only helpers are never used to signal Windows processes. See job_windows.go.

const readNoFollow = os.O_RDONLY

const psFlags = ""

func ownedByMe(fs.FileInfo) bool { return false }

func prepareBackups(dir string) error { return privatefile.EnsureDir(dir) }

func privatePartial(path string, info fs.FileInfo) bool {
	return info.Mode().IsRegular() && privatefile.Check(filepath.Dir(path)) == nil
}

// Refuse links even into the task folder. Compare the open object with
// the caller's Lstat and verify its final name, link count and owner.
func backupSource(f *os.File, info fs.FileInfo) bool {
	defer runtime.KeepAlive(f)
	h := windows.Handle(f.Fd())
	var data windows.ByHandleFileInformation
	if windows.GetFileInformationByHandle(h, &data) != nil || data.NumberOfLinks != 1 || data.FileAttributes&(windows.FILE_ATTRIBUTE_REPARSE_POINT|windows.FILE_ATTRIBUTE_DIRECTORY) != 0 {
		return false
	}
	current, err := f.Stat()
	if err != nil || !os.SameFile(info, current) {
		return false
	}
	final, err := foldersnap.ResolvePath(f.Name())
	if err != nil || !strings.EqualFold(final, filepath.Clean(f.Name())) {
		return false
	}
	sd, err := windows.GetSecurityInfo(h, windows.SE_FILE_OBJECT, windows.OWNER_SECURITY_INFORMATION)
	if err != nil {
		return false
	}
	owner, _, err := sd.Owner()
	if err != nil || owner == nil {
		return false
	}
	user, err := windows.GetCurrentProcessToken().GetTokenUser()
	return err == nil && owner.Equals(user.User.Sid)
}

func ownedDocument(path string, info fs.FileInfo) bool {
	if checkBackupPath(path, false) != nil {
		return false
	}
	f, err := os.Open(path)
	if err != nil {
		return false
	}
	defer f.Close()
	return backupSource(f, info)
}

func inode(fs.FileInfo) uint64 { return 0 }

func tryLock(f *os.File) error {
	defer runtime.KeepAlive(f)
	// Lock a byte beyond the 1 GiB archive ceiling, not the ZIP header.
	err := windows.LockFileEx(windows.Handle(f.Fd()), windows.LOCKFILE_EXCLUSIVE_LOCK|windows.LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &windows.Overlapped{OffsetHigh: 1})
	if errors.Is(err, windows.ERROR_LOCK_VIOLATION) {
		return syscall.EWOULDBLOCK
	}
	return err
}

func newSession() *syscall.SysProcAttr {
	return &syscall.SysProcAttr{CreationFlags: windows.CREATE_NO_WINDOW}
}

func signalGroup(int, syscall.Signal) error { return errors.ErrUnsupported }

func signal(int, syscall.Signal) error { return errors.ErrUnsupported }

func sessionID(int) (int, error) { return 0, errors.ErrUnsupported }

// PrepareHome isolates saved session versions from other local accounts.
func PrepareHome(home string) error { return privatefile.EnsureDir(home) }

func safeVersionHome(home string, _ fs.FileInfo) bool { return privatefile.Check(home) == nil }

func safeVersionDir(root *os.Root, name string, info fs.FileInfo) bool {
	f, err := root.Open(name)
	if err != nil {
		return false
	}
	defer f.Close()
	got, err := f.Stat()
	return err == nil && os.SameFile(info, got) && privatefile.CheckChild(f) == nil
}
