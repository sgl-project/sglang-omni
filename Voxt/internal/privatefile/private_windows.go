// Package privatefile creates and verifies private staging paths for exports
// and temporary application endpoints.
package privatefile

import (
	"crypto/rand"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"unsafe"

	"golang.org/x/sys/windows"
)

var errAccess = errors.New("cannot verify a private Windows access list on the destination volume")

// A protected DACL with one user ACE. Children of a staging directory
// inherit the same restriction, including transient SQLite WAL files.
func descriptor(dir bool) (*windows.SECURITY_DESCRIPTOR, error) {
	user, err := windows.GetCurrentProcessToken().GetTokenUser()
	if err != nil {
		return nil, err
	}
	flags := ""
	if dir {
		flags = "OICI"
	}
	sid := user.User.Sid.String()
	return windows.SecurityDescriptorFromString("O:" + sid + "D:P(A;" + flags + ";FA;;;" + sid + ")")
}

func TempDir(parent, prefix string) (string, error) {
	if parent == "" {
		parent = os.TempDir()
	}
	if prefix == "" || !filepath.IsLocal(prefix) || filepath.Base(prefix) != prefix {
		return "", os.ErrInvalid
	}
	dir := filepath.Join(parent, prefix+rand.Text())
	if err := createDir(dir); err != nil {
		return "", err
	}
	return dir, nil
}

// EnsureDir creates a private home or verifies the caller's existing
// directory. Do not change an existing path's ACL to make a check pass.
func EnsureDir(dir string) error {
	if err := os.MkdirAll(filepath.Dir(dir), 0o700); err != nil {
		return err
	}
	if err := createDir(dir); !errors.Is(err, os.ErrExist) {
		return err
	}
	return Check(dir)
}

func createDir(dir string) error {
	sd, err := descriptor(true)
	if err != nil {
		return err
	}
	sa := windows.SecurityAttributes{Length: uint32(unsafe.Sizeof(windows.SecurityAttributes{})), SecurityDescriptor: sd}
	name, err := windows.UTF16PtrFromString(dir)
	if err != nil {
		return err
	}
	if err = windows.CreateDirectory(name, &sa); err != nil {
		return err
	}
	if err = Check(dir); err != nil {
		_ = os.Remove(dir)
		return err
	}
	return nil
}

// Seal pins the new file's own access list. A rename from a private
// directory into a shared folder must not grant additional access.
func Seal(path string) error {
	info, err := os.Lstat(path)
	if err != nil {
		return err
	}
	if !info.Mode().IsRegular() {
		return os.ErrInvalid
	}
	sd, err := descriptor(false)
	if err != nil {
		return err
	}
	acl, _, err := sd.DACL()
	if err != nil || acl == nil {
		return errAccess
	}
	err = windows.SetNamedSecurityInfo(path, windows.SE_FILE_OBJECT,
		windows.DACL_SECURITY_INFORMATION|windows.PROTECTED_DACL_SECURITY_INFORMATION, nil, nil, acl, nil)
	runtime.KeepAlive(sd)
	if err != nil {
		return fmt.Errorf("restrict export: %w", err)
	}
	return Check(path)
}

// Check reads the ACL back. FAT volumes can accept security attributes
// without enforcing them, so creating the object is not proof of privacy.
func Check(path string) error {
	info, err := os.Lstat(path)
	if err != nil {
		return err
	}
	if !info.IsDir() && !info.Mode().IsRegular() {
		return errAccess
	}
	sd, err := windows.GetNamedSecurityInfo(path, windows.SE_FILE_OBJECT, windows.DACL_SECURITY_INFORMATION|windows.OWNER_SECURITY_INFORMATION)
	if err != nil {
		return err
	}
	control, _, err := sd.Control()
	if err != nil || control&windows.SE_DACL_PROTECTED == 0 {
		return errAccess
	}
	return checkAccess(sd, info.IsDir())
}

// CheckChild verifies a directory reached through an os.Root. Its one
// user ACE may be inherited from a private parent.
func CheckChild(f *os.File) error {
	defer runtime.KeepAlive(f)
	var info windows.ByHandleFileInformation
	if err := windows.GetFileInformationByHandle(windows.Handle(f.Fd()), &info); err != nil {
		return err
	}
	if info.FileAttributes&(windows.FILE_ATTRIBUTE_REPARSE_POINT|windows.FILE_ATTRIBUTE_DIRECTORY) != windows.FILE_ATTRIBUTE_DIRECTORY {
		return errAccess
	}
	sd, err := windows.GetSecurityInfo(windows.Handle(f.Fd()), windows.SE_FILE_OBJECT, windows.DACL_SECURITY_INFORMATION|windows.OWNER_SECURITY_INFORMATION)
	if err != nil {
		return err
	}
	return checkAccess(sd, true)
}

func checkAccess(sd *windows.SECURITY_DESCRIPTOR, dir bool) error {
	user, err := windows.GetCurrentProcessToken().GetTokenUser()
	if err != nil {
		return err
	}
	owner, _, err := sd.Owner()
	if err != nil || owner == nil || !owner.Equals(user.User.Sid) {
		return errAccess
	}
	acl, _, err := sd.DACL()
	if err != nil || acl == nil || acl.AceCount != 1 {
		return errAccess
	}
	var entry *windows.ACCESS_ALLOWED_ACE
	if windows.GetAce(acl, 0, &entry) != nil || entry == nil || entry.Header.AceType != windows.ACCESS_ALLOWED_ACE_TYPE {
		return errAccess
	}
	if dir && (entry.Header.AceFlags&3 != 3 || entry.Header.AceFlags&12 != 0) {
		// Both OBJECT_INHERIT and CONTAINER_INHERIT, with no restriction.
		return errAccess
	}
	sid := (*windows.SID)(unsafe.Pointer(&entry.SidStart))
	if !sid.IsValid() || !sid.Equals(user.User.Sid) {
		return errAccess
	}
	runtime.KeepAlive(sd)
	return nil
}
