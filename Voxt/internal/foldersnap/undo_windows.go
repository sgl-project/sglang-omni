package foldersnap

import (
	"io/fs"
	"os"
)

const readFile = os.O_RDONLY

// singleLink is false: Windows has no tasks (macOS only), and a FileInfo there
// does not count hard links, so no file is fingerprinted for an undo.
func singleLink(fs.FileInfo) bool { return false }
