package foldersnap

import (
	"archive/zip"
	"crypto/rand"
	"crypto/sha256"
	"errors"
	"io"
	"io/fs"
	"os"
	"path"
	"slices"
	"strings"
)

// Archive identifies the ZIP saved before a turn. The proof lives only
// in memory: a path read back from task history cannot authorize a restore.
type Archive struct {
	Path   string
	SHA256 [sha256.Size]byte
	Folder fs.FileInfo
}

// Undo is a single file the user can choose. A directory diff cannot
// distinguish the user's edits from dsh's, so never roll back a whole tree.
type Undo struct {
	Path, Kind string
	archive    *Archive
	after      fs.FileInfo
	sum        [sha256.Size]byte
}

var ErrChanged = errors.New("the file or its backup has changed")

// UndoFiles flattens directory changes and shows both paths of a move.
// Only fingerprint files that changed, with the same byte limit as the ZIP.
func UndoFiles(dir string, a *Archive, before, after Folder) []Undo {
	if a == nil || before == nil || after == nil {
		return nil
	}
	root, err := a.open(dir)
	if err != nil {
		return nil
	}
	defer root.Close()
	was, now := before.byPath(), after.byPath()
	var files []Undo
	for _, e := range before {
		if _, exists := now[e.path]; !exists && e.mode.IsRegular() {
			files = append(files, Undo{Path: e.path, Kind: Deleted, archive: a})
		}
	}
	var left int64 = 256 << 20
	for _, e := range after {
		old, existed := was[e.path]
		if !e.mode.IsRegular() || e == old || existed && !old.mode.IsRegular() || e.size > left {
			continue
		}
		left -= e.size
		u := Undo{Path: e.path, Kind: New, archive: a}
		if existed {
			u.Kind = Changed
		}
		if checkParents(root, e.path, false) != nil {
			continue
		}
		u.after, u.sum, err = fingerprint(root, e.path)
		if err == nil && u.after.Size() == e.size && u.after.ModTime().UnixNano() == e.time && u.after.Mode() == e.mode {
			files = append(files, u)
		}
	}
	slices.SortFunc(files, func(a, b Undo) int { return strings.Compare(a.Path, b.Path) })
	return files
}

func (a *Archive) open(dir string) (*os.Root, error) {
	root, err := os.OpenRoot(dir)
	if err != nil {
		return nil, err
	}
	info, err := root.Stat(".")
	if err != nil || !os.SameFile(info, a.Folder) {
		root.Close()
		return nil, ErrChanged
	}
	return root, nil
}

func checkParents(root *os.Root, name string, create bool) error {
	parent := "."
	parts := strings.Split(name, "/")
	for _, part := range parts[:len(parts)-1] {
		parent = path.Join(parent, part)
		info, err := root.Lstat(parent)
		if create && errors.Is(err, fs.ErrNotExist) {
			if err = root.Mkdir(parent, 0700); err != nil {
				return err
			}
			continue
		}
		if err != nil || !info.IsDir() {
			return ErrChanged
		}
	}
	return nil
}

func fingerprint(root *os.Root, name string) (fs.FileInfo, [32]byte, error) {
	var sum [32]byte
	// On Windows opening a leaf can follow a reparse point. Inspect
	// the entry itself, then verify the opened handle before reading.
	leaf, err := root.Lstat(name)
	if err != nil || !leaf.Mode().IsRegular() {
		return nil, sum, ErrChanged
	}
	f, err := root.OpenFile(name, readFile, 0)
	if err != nil {
		return nil, sum, err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil || !info.Mode().IsRegular() || info.Size() > 256<<20 || !os.SameFile(leaf, info) || !singleLink(f, info) {
		return nil, sum, ErrChanged
	}
	h := sha256.New()
	if n, err := io.Copy(h, io.LimitReader(f, info.Size()+1)); err != nil || n != info.Size() {
		return nil, sum, ErrChanged
	}
	copy(sum[:], h.Sum(nil))
	return info, sum, nil
}

func (u Undo) matches(root *os.Root, name string) bool {
	info, sum, err := fingerprint(root, name)
	// note (Xinhao Tan): compare the bytes, not the inode or the time, since undoing a later turn puts the same bytes back as a new file.
	return err == nil && info.Mode() == u.after.Mode() && sum == u.sum
}

// Apply restores only this file. Keep the displaced inode under .trash so
// even an open editor writing to that inode cannot lose its edits. A link
// publishes the restored file only if the destination is still vacant.
func (u Undo) Apply(dir string) (saved string, err error) {
	if u.archive == nil || !fs.ValidPath(u.Path) || u.Path == "." || u.Path == ".trash" || strings.HasPrefix(u.Path, ".trash/") {
		return "", ErrChanged
	}
	root, err := u.archive.open(dir)
	if err != nil {
		return "", err
	}
	defer root.Close()
	if u.after != nil && (checkParents(root, u.Path, false) != nil || !u.matches(root, u.Path)) {
		return "", ErrChanged
	}
	if u.after == nil {
		if _, err := root.Lstat(u.Path); !errors.Is(err, fs.ErrNotExist) {
			return "", ErrChanged
		}
	}
	space := ".trash/undo-" + rand.Text()
	if err := checkParents(root, space, true); err != nil {
		return "", err
	}
	if err := root.Mkdir(space, 0700); err != nil {
		return "", err
	}
	stage := space + "/.original-" + rand.Text()
	defer func() {
		if e := root.Remove(stage); e != nil && !errors.Is(e, fs.ErrNotExist) {
			err = errors.Join(err, e)
		}
		if saved == "" {
			err = errors.Join(err, root.Remove(space))
		}
	}()
	if err := u.restore(root, stage); err != nil {
		return "", err
	}
	if err := checkParents(root, u.Path, u.Kind == Deleted); err != nil {
		return "", err
	}
	if u.Kind == Changed {
		// Some removable volumes cannot publish via a hard link. Fail before
		// displacing anything there so the current file stays in place.
		probe := space + "/link"
		if err := root.Link(stage, probe); err != nil {
			return "", err
		}
		if err := root.Remove(probe); err != nil {
			return "", err
		}
	}
	if u.after != nil {
		if !u.matches(root, u.Path) {
			return "", ErrChanged
		}
		saved = space + "/" + path.Base(u.Path)
		if err := root.Rename(u.Path, saved); err != nil {
			return "", err
		}
		if !u.matches(root, saved) {
			return saved, errors.Join(ErrChanged, root.Link(saved, u.Path))
		}
	}
	if u.Kind != New {
		if err := root.Link(stage, u.Path); err != nil {
			if saved != "" {
				err = errors.Join(err, root.Link(saved, u.Path))
			}
			return saved, err
		}
	}
	return saved, nil
}

// Verify the ZIP produced by this turn before extracting a single entry.
// No file names from the archive are used as filesystem destinations.
func (u Undo) restore(root *os.Root, stage string) error {
	f, err := os.OpenFile(u.archive.Path, readFile, 0)
	if err != nil {
		return err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil || !info.Mode().IsRegular() || info.Size() > 1<<30 {
		return ErrChanged
	}
	h := sha256.New()
	if _, err = io.CopyN(h, f, info.Size()); err != nil || [32]byte(h.Sum(nil)) != u.archive.SHA256 {
		return ErrChanged
	}
	z, err := zip.NewReader(f, info.Size())
	if err != nil {
		return err
	}
	if u.Kind == New {
		if _, err := fs.Stat(z, u.Path); !errors.Is(err, fs.ErrNotExist) {
			return ErrChanged
		}
		return nil
	}
	src, err := z.Open(u.Path)
	if err != nil {
		return err
	}
	defer src.Close()
	entry, err := src.Stat()
	if err != nil || !entry.Mode().IsRegular() || entry.Size() > 256<<20 {
		return ErrChanged
	}
	out, err := root.OpenFile(stage, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	if err != nil {
		return err
	}
	n, err := io.Copy(out, io.LimitReader(src, entry.Size()+1))
	if n != entry.Size() {
		err = errors.Join(err, ErrChanged)
	}
	// Creation applies the current umask. Restore the original permission
	// bits on the staged file before publishing it, so an earlier undo
	// can still distinguish a manual chmod from this restore.
	if err == nil {
		err = out.Chmod(entry.Mode().Perm())
	}
	return errors.Join(err, out.Sync(), out.Close())
}
