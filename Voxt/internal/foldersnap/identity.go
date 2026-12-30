package foldersnap

import (
	"io/fs"
	"os"
)

// KeepIdentity reads info's file identity now, for os.SameFile to compare
// later: on Windows Go reads it at the first comparison, through the path,
// so a file put in this one's place would pass for it.
func KeepIdentity(info fs.FileInfo) fs.FileInfo {
	os.SameFile(info, info)
	return info
}
