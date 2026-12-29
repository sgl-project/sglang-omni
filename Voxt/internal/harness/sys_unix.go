//go:build !windows

package harness

import (
	"io/fs"
	"net"
	"os"
	"path/filepath"
	"syscall"
	"time"
)

const readNoFollow = os.O_RDONLY | syscall.O_NOFOLLOW | syscall.O_NONBLOCK

func ownedByMe(info fs.FileInfo) bool {
	return int(info.Sys().(*syscall.Stat_t).Uid) == os.Geteuid()
}

func ownedDocument(_ string, info fs.FileInfo) bool {
	return ownedByMe(info) && singleLink(info)
}

func prepareBackups(dir string) error                { return os.MkdirAll(dir, 0700) }
func backupSource(*os.File, fs.FileInfo) bool        { return true }
func privatePartial(_ string, info fs.FileInfo) bool { return info.Mode() == 0600 }

func singleLink(info fs.FileInfo) bool {
	st, ok := info.Sys().(*syscall.Stat_t)
	return ok && st.Nlink == 1
}

func inode(info fs.FileInfo) uint64 { return uint64(info.Sys().(*syscall.Stat_t).Ino) }

func tryLock(f *os.File) error { return syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB) }

func attachJob(int) (processJob, error) { return nil, nil }

func (p *process) connectPlugin(_ map[string]string, wait time.Duration) (pluginStream, error) {
	return net.DialTimeout("unix", filepath.Join(p.dir, "s"), wait)
}

func newSession() *syscall.SysProcAttr { return &syscall.SysProcAttr{Setsid: true} }

func signalGroup(pid int, sig syscall.Signal) error { return syscall.Kill(-pid, sig) }

func signal(pid int, sig syscall.Signal) error { return syscall.Kill(pid, sig) }

// PrepareHome isolates task sessions from the user's other tools.
func PrepareHome(home string) error { return os.MkdirAll(home, 0o700) }

func safeVersionHome(_ string, info fs.FileInfo) bool {
	return info.Mode().Perm()&0022 == 0 && ownedByMe(info)
}

func safeVersionDir(_ *os.Root, _ string, info fs.FileInfo) bool {
	return info.Mode().Perm()&0077 == 0
}
