// Package foldersnap tells what changed in a folder: Look lists what it
// holds, and Diff names what differs between two looks, as a user would:
// a file renamed is one change, and so is a folder with all it holds.
//
// Imports: nothing internal.
package foldersnap

import (
	"errors"
	"io/fs"
	"os"
	"path"
	"runtime"
	"slices"
	"strconv"
	"strings"
)

// ErrTooLarge: the folder holds more than Look was told to list.
var ErrTooLarge = errors.New("the folder is larger than the limit")

// entry is one file, folder or link, by its path from the folder, with "/".
type entry struct {
	path string
	mode fs.FileMode
	size int64
	time int64  // modification time, ns; of a folder only that it is one counts
	link string // where a link points
}

// Folder is what a folder held at a Look, parents before children.
type Folder []entry

// Look lists dir, at most most entries. Left out are .trash, where Harness
// puts a file it deletes and the old version of one it overwrites (to the
// user that file is deleted, or changed), the files Finder writes for
// itself as the user looks, and sockets and devices. Resolve the selected root only.
// Links inside the folder are recorded, with where they point, without
// following them.
func Look(dir string, most int) (Folder, error) {
	// A Windows junction used as the selected root can enumerate as an
	// empty irregular entry through Root.FS. Follow just that selection,
	// then pin the selected object. Descendants remain links.
	selected, err := os.Stat(dir)
	if err != nil {
		return nil, err
	}
	resolved, err := ResolvePath(dir)
	if err != nil {
		return nil, err
	}
	root, err := os.OpenRoot(resolved)
	if err != nil {
		return nil, err
	}
	defer root.Close()
	pinned, err := root.Stat(".")
	if err != nil {
		return nil, err
	}
	if !os.SameFile(selected, pinned) {
		return nil, os.ErrPermission
	}
	folder := Folder{}
	err = fs.WalkDir(root.FS(), ".", func(rel string, d fs.DirEntry, err error) error {
		if err != nil || rel == "." {
			return err
		}
		if rel == ".trash" && d.IsDir() {
			return fs.SkipDir
		}
		// Go reports Windows directory junctions as irregular entries. Read
		// only their target, never descend through them.
		irregular := runtime.GOOS == "windows" && d.Type() == fs.ModeIrregular
		if finderOwn(d.Name()) || !irregular && d.Type()&^(fs.ModeDir|fs.ModeSymlink) != 0 {
			return nil
		}
		e := entry{path: rel, mode: fs.ModeDir}
		if !d.IsDir() {
			info, err := d.Info()
			if err != nil {
				return err
			}
			e.mode, e.size, e.time = info.Mode(), info.Size(), info.ModTime().UnixNano()
			if irregular || e.mode&fs.ModeSymlink != 0 {
				if e.link, err = root.Readlink(rel); err != nil {
					if irregular {
						return nil // another kind of reparse point, not a readable link
					}
					return err
				}
				e.mode = e.mode&^fs.ModeIrregular | fs.ModeSymlink
			}
		}
		if len(folder) == most {
			return ErrTooLarge
		}
		folder = append(folder, e)
		return nil
	})
	if err != nil {
		return nil, err
	}
	return folder, nil
}

// finderOwn reports whether name is of a file Finder writes for itself: a
// folder's view, its custom icon, the ._ files of other disks.
func finderOwn(name string) bool {
	return name == ".DS_Store" || name == "Icon\r" || strings.HasPrefix(name, "._")
}

func (f Folder) byPath() map[string]entry {
	all := make(map[string]entry, len(f))
	for _, e := range f {
		all[e.path] = e
	}
	return all
}

// holds is what a file or a folder is known by under another name: a move
// keeps the size and the time of files. "" for what has no file in it.
func (f Folder) holds(e entry) string {
	file := func(e entry) string { return strconv.FormatInt(e.size, 10) + " " + strconv.FormatInt(e.time, 10) }
	if e.mode.IsRegular() {
		return file(e)
	}
	var files []string
	for _, in := range f {
		if rest, ok := strings.CutPrefix(in.path, e.path+"/"); ok && in.mode.IsRegular() {
			files = append(files, rest+" "+file(in))
		}
	}
	return strings.Join(files, "\n")
}

// The kinds of a Change.
const (
	New     = "new"
	Changed = "changed"
	Deleted = "deleted"
	Moved   = "moved"
)

// Change is what happened to one file or folder: its path and, when it
// was Moved, where to.
type Change struct {
	Path string `json:"path"`
	Kind string `json:"kind"`
	To   string `json:"to,omitempty"`
}

// Diff is what differs between then and now, by path. What is in a folder
// that is new or gone is told by the folder.
func Diff(then, now Folder) []Change {
	was, is := then.byPath(), now.byPath()
	var changes []Change
	var gone []entry
	for _, e := range then {
		switch cur, there := is[e.path]; {
		case !there && !inNew(e.path, is, was):
			gone = append(gone, e)
		case there && e != cur:
			changes = append(changes, Change{Path: e.path, Kind: Changed})
		}
	}
	made := map[string]bool{}
	from := map[string][]string{} // new paths, by what they hold
	for _, e := range now {
		if _, there := was[e.path]; there {
			continue
		}
		alone := !inNew(e.path, was, is)
		if alone {
			made[e.path] = true
		}
		if alone || e.mode.IsRegular() {
			if key := now.holds(e); key != "" {
				from[key] = append(from[key], e.path)
			}
		}
	}
	for _, e := range gone {
		key := then.holds(e)
		i := movedTo(path.Base(e.path), from[key])
		if i < 0 {
			changes = append(changes, Change{Path: e.path, Kind: Deleted})
			continue
		}
		to := from[key][i]
		changes = append(changes, Change{Path: e.path, Kind: Moved, To: to})
		from[key] = slices.Delete(from[key], i, i+1)
		delete(made, to)
	}
	for at := range made {
		changes = append(changes, Change{Path: at, Kind: New})
	}
	slices.SortFunc(changes, func(a, b Change) int { return strings.Compare(a.Path, b.Path) })
	return changes
}

// movedTo is which of paths a file or folder called name went to: the only
// one, or the one that has its name. -1: none, or it cannot be told.
func movedTo(name string, paths []string) int {
	if len(paths) == 1 {
		return 0
	}
	return slices.IndexFunc(paths, func(to string) bool { return path.Base(to) == name })
}

// inNew reports whether a folder above at is in is and was none in was.
func inNew(at string, was, is map[string]entry) bool {
	for dir := path.Dir(at); dir != "."; dir = path.Dir(dir) {
		if is[dir].mode.IsDir() && !was[dir].mode.IsDir() {
			return true
		}
	}
	return false
}
