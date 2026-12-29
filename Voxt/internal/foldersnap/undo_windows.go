package foldersnap

import (
	"io/fs"
	"os"
	"runtime"

	"golang.org/x/sys/windows"
)

const readFile = os.O_RDONLY

// os.FileInfo.Sys on Windows returns the attributes but no link count.
// Query the already open file, not a second handle resolved from its name.
func singleLink(f *os.File, _ fs.FileInfo) bool {
	var info windows.ByHandleFileInformation
	err := windows.GetFileInformationByHandle(windows.Handle(f.Fd()), &info)
	runtime.KeepAlive(f)
	return err == nil && info.NumberOfLinks == 1 && info.FileAttributes&windows.FILE_ATTRIBUTE_REPARSE_POINT == 0
}
