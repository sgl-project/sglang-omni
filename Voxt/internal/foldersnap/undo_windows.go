package foldersnap

import (
	"io/fs"
	"os"

	"golang.org/x/sys/windows"
)

const readFile = os.O_RDONLY

// singleLink says whether the open file has no other hard link: a Windows
// FileInfo does not count them, its handle does.
func singleLink(f *os.File, _ fs.FileInfo) bool {
	var data windows.ByHandleFileInformation
	return windows.GetFileInformationByHandle(windows.Handle(f.Fd()), &data) == nil && data.NumberOfLinks == 1
}
