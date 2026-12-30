package foldersnap

import (
	"io/fs"
	"path/filepath"
	"strings"

	"golang.org/x/sys/windows"
)

// RealPath is path with every link resolved. On Windows that includes a
// junction, which filepath.EvalSymlinks leaves as it is and any user can
// make: the system says where the file it opens is.
func RealPath(path string) (string, error) {
	path, err := filepath.Abs(path)
	if err != nil {
		return "", err
	}
	name, err := windows.UTF16PtrFromString(path)
	if err != nil {
		return "", err
	}
	h, err := windows.CreateFile(name, 0, windows.FILE_SHARE_READ|windows.FILE_SHARE_WRITE|windows.FILE_SHARE_DELETE, nil,
		windows.OPEN_EXISTING, windows.FILE_FLAG_BACKUP_SEMANTICS, 0)
	if err != nil {
		return "", &fs.PathError{Op: "realpath", Path: path, Err: err}
	}
	defer windows.CloseHandle(h)
	buf := make([]uint16, windows.MAX_LONG_PATH)
	n, err := windows.GetFinalPathNameByHandle(h, &buf[0], uint32(len(buf)), volumeNameDOS)
	if err != nil {
		return "", &fs.PathError{Op: "realpath", Path: path, Err: err}
	}
	real := windows.UTF16ToString(buf[:n])
	if rest, ok := strings.CutPrefix(real, `\\?\UNC\`); ok {
		return `\\` + rest, nil
	}
	return strings.TrimPrefix(real, `\\?\`), nil
}

const volumeNameDOS = 0 // VOLUME_NAME_DOS: C:\ rather than a volume's GUID

// SamePath reports whether a and b name the same path, as the system
// compares names: Windows does not regard case.
func SamePath(a, b string) bool { return strings.EqualFold(a, b) }

// LinkInfo is what the file at path, a link itself rather than what it
// names, holds about itself: its index and its hard links, which a Windows
// FileInfo does not count.
func LinkInfo(path string) (windows.ByHandleFileInformation, error) {
	var data windows.ByHandleFileInformation
	name, err := windows.UTF16PtrFromString(path)
	if err != nil {
		return data, err
	}
	h, err := windows.CreateFile(name, 0, windows.FILE_SHARE_READ|windows.FILE_SHARE_WRITE|windows.FILE_SHARE_DELETE, nil,
		windows.OPEN_EXISTING, windows.FILE_FLAG_BACKUP_SEMANTICS|windows.FILE_FLAG_OPEN_REPARSE_POINT, 0)
	if err != nil {
		return data, err
	}
	defer windows.CloseHandle(h)
	return data, windows.GetFileInformationByHandle(h, &data)
}
