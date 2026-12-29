package foldersnap

import (
	"path/filepath"
	"strings"

	"golang.org/x/sys/windows"
)

// ResolvePath returns the final name of an existing selection, including
// Windows directory junctions, which EvalSymlinks can leave unchanged.
func ResolvePath(path string) (string, error) {
	name, err := windows.UTF16PtrFromString(path)
	if err != nil {
		return "", err
	}
	h, err := windows.CreateFile(name, windows.FILE_READ_ATTRIBUTES, windows.FILE_SHARE_READ|windows.FILE_SHARE_WRITE|windows.FILE_SHARE_DELETE, nil, windows.OPEN_EXISTING, windows.FILE_FLAG_BACKUP_SEMANTICS, 0)
	if err != nil {
		return "", err
	}
	defer windows.CloseHandle(h)
	buf := make([]uint16, 512)
	for {
		n, err := windows.GetFinalPathNameByHandle(h, &buf[0], uint32(len(buf)), 0)
		if err != nil {
			return "", err
		}
		if n >= uint32(len(buf)) {
			buf = make([]uint16, n+1)
			continue
		}
		resolved := windows.UTF16ToString(buf[:n])
		if name, ok := strings.CutPrefix(resolved, "\\\\?\\UNC\\"); ok {
			resolved = "\\\\" + name
		} else if name, ok := strings.CutPrefix(resolved, "\\\\?\\"); ok && len(name) >= 3 && name[1] == ':' && name[2] == '\\' {
			resolved = name
		}
		return filepath.Clean(resolved), nil
	}
}
