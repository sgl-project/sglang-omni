package harness

import (
	"errors"
	"io/fs"
	"os"
	"syscall"
)

// Voice tasks run on macOS only. On Windows these keep the package building and
// fail closed: no file passes the ownership checks, and no lock or signal works.

const readNoFollow = os.O_RDONLY

const psFlags = ""

func ownedByMe(fs.FileInfo) bool { return false }

func singleLink(fs.FileInfo) bool { return false }

func inode(fs.FileInfo) uint64 { return 0 }

func tryLock(*os.File) error { return errors.ErrUnsupported }

func newSession() *syscall.SysProcAttr { return &syscall.SysProcAttr{} }

func signalGroup(int, syscall.Signal) error { return errors.ErrUnsupported }

func signal(int, syscall.Signal) error { return errors.ErrUnsupported }

func sessionID(int) (int, error) { return 0, errors.ErrUnsupported }
