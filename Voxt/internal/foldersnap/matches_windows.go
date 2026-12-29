package foldersnap

import "io/fs"

// MatchesFile checks an already open file against this scan, without resolving
// a name or following a link. Only a regular file can match.
func (f Folder) MatchesFile(path string, info fs.FileInfo) bool {
	for _, e := range f {
		if e.path == path {
			return info != nil && e.mode.IsRegular() && e.mode == info.Mode() &&
				e.size == info.Size() && e.time == info.ModTime().UnixNano()
		}
	}
	return false
}
