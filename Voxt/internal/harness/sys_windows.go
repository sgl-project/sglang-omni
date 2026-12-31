package harness

import (
	"errors"
	"io/fs"
	"os"
	"sync"
	"syscall"
	"unsafe"

	"golang.org/x/sys/windows"

	"github.com/sgl-project/sglang-omni/Voxt/internal/foldersnap"
)

// What the Mac reads from a file's mode bits and owner, Windows has in its
// security descriptor; what a POSIX session holds, a job object holds here.

// PATH is the user's: Windows apps get it from the registry, whatever
// started them.
const (
	defaultPath = ""
	morePath    = ""
)

// systemEnv is what Windows programs read to find the system, the user's
// folders and their own temporary folder: without them PowerShell and the
// task sandbox look for these under C:\Windows.
var systemEnv = []string{
	"SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "COMSPEC", "PATHEXT", "TEMP", "TMP",
	"USERPROFILE", "HOMEDRIVE", "HOMEPATH", "APPDATA", "LOCALAPPDATA", "PROGRAMDATA",
	"PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMW6432", "COMMONPROGRAMFILES", "COMMONPROGRAMFILES(X86)", "COMMONPROGRAMW6432",
	"PUBLIC", "ALLUSERSPROFILE", "USERNAME", "USERDOMAIN", "COMPUTERNAME", "OS",
	"NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE", "PROCESSOR_IDENTIFIER", "PSMODULEPATH",
}

const readNoFollow = os.O_RDONLY

// me is this user's SID, and system and admins the SIDs that may anyway:
// the process's own token and well-known SIDs, which are always there.
var (
	me = sync.OnceValue(func() *windows.SID {
		user, err := windows.GetCurrentProcessToken().GetTokenUser()
		if err != nil {
			panic(err)
		}
		sid, err := user.User.Sid.Copy()
		if err != nil {
			panic(err)
		}
		return sid
	})
	system = sync.OnceValue(func() *windows.SID { return wellKnown(windows.WinLocalSystemSid) })
	admins = sync.OnceValue(func() *windows.SID { return wellKnown(windows.WinBuiltinAdministratorsSid) })
)

func wellKnown(kind windows.WELL_KNOWN_SID_TYPE) *windows.SID {
	sid, err := windows.CreateWellKnownSid(kind)
	if err != nil {
		panic(err)
	}
	return sid
}

func security(path string) (*windows.SECURITY_DESCRIPTOR, error) {
	return windows.GetNamedSecurityInfo(path, windows.SE_FILE_OBJECT, windows.OWNER_SECURITY_INFORMATION|windows.DACL_SECURITY_INFORMATION)
}

func ownedByMe(path string, _ fs.FileInfo) bool {
	sd, err := security(path)
	if err != nil {
		return false
	}
	owner, _, err := sd.Owner()
	return err == nil && owner.Equals(me())
}

// Rights that let another change, or read, a file or a folder.
const (
	fileDeleteChild = 0x40 // FILE_DELETE_CHILD

	writeRights = windows.FILE_WRITE_DATA | windows.FILE_APPEND_DATA | windows.FILE_WRITE_EA | windows.FILE_WRITE_ATTRIBUTES |
		fileDeleteChild | windows.DELETE | windows.WRITE_DAC | windows.WRITE_OWNER | windows.GENERIC_WRITE | windows.GENERIC_ALL
	readRights = windows.FILE_READ_DATA | windows.FILE_READ_EA | windows.GENERIC_READ | windows.GENERIC_ALL
)

// closedTo reports that others may not do with the file what the bits
// others give them on a Mac: 0022 is writing, 0044 reading. This user, the
// system and the administrators, which can anyway, are not others.
func closedTo(path string, _ fs.FileInfo, others fs.FileMode) bool {
	var rights uint32
	if others&0o022 != 0 {
		rights |= writeRights
	}
	if others&0o044 != 0 {
		rights |= readRights
	}
	sd, err := security(path)
	if err != nil {
		return false
	}
	dacl, _, err := sd.DACL()
	if err != nil || dacl == nil { // no list lets everyone in
		return false
	}
	for i := range uint32(dacl.AceCount) {
		var ace *windows.ACCESS_ALLOWED_ACE
		if windows.GetAce(dacl, i, &ace) != nil {
			return false
		}
		if ace.Header.AceFlags&windows.INHERIT_ONLY_ACE != 0 || ace.Header.AceType == windows.ACCESS_DENIED_ACE_TYPE {
			continue
		}
		if ace.Header.AceType != windows.ACCESS_ALLOWED_ACE_TYPE {
			return false // a kind this check does not read
		}
		sid := (*windows.SID)(unsafe.Pointer(&ace.SidStart))
		if sid.Equals(me()) || sid.Equals(system()) || sid.Equals(admins()) {
			continue
		}
		if uint32(ace.Mask)&rights != 0 {
			return false
		}
	}
	return true
}

// modeIs is the mode the Mac wants, for the rights it gives others.
func modeIs(path string, info fs.FileInfo, want fs.FileMode) bool {
	return closedTo(path, info, 0o077&^want)
}

func singleLink(path string, _ fs.FileInfo) bool {
	data, err := foldersnap.LinkInfo(path)
	return err == nil && data.NumberOfLinks == 1
}

func inode(path string, _ fs.FileInfo) uint64 {
	data, err := foldersnap.LinkInfo(path)
	if err != nil {
		return 0
	}
	return uint64(data.FileIndexHigh)<<32 | uint64(data.FileIndexLow)
}

// unlockToRemove closes f, which holds a lock on itself or its folder:
// Windows removes no file that is open.
func unlockToRemove(f *os.File) { _ = f.Close() }

// tryLock locks a byte past any end the file will have: a Windows lock
// keeps others from the bytes it covers.
func tryLock(f *os.File) error {
	var o windows.Overlapped
	o.Offset, o.OffsetHigh = 0, 0xffffffff
	err := windows.LockFileEx(windows.Handle(f.Fd()), windows.LOCKFILE_EXCLUSIVE_LOCK|windows.LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &o)
	if errors.Is(err, windows.ERROR_LOCK_VIOLATION) || errors.Is(err, windows.ERROR_IO_PENDING) {
		return syscall.EWOULDBLOCK
	}
	return err
}

// closeToRemove closes the root in a folder: Windows removes no folder
// that is open.
func closeToRemove(root *os.Root) { _ = root.Close() }
