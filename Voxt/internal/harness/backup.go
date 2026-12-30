package harness

import (
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"time"
)

// VersionDir finds the earlier copies of a conversation's files, also after
// restart. Never follow a link from the runtime's home into another folder.
func VersionDir(home, sessionID string) (string, error) {
	root, err := openVersions(home, sessionID, false)
	if err != nil {
		return "", err
	}
	defer root.Close()
	entries, err := fs.ReadDir(root.FS(), sessionID)
	if err != nil {
		return "", err
	}
	for _, e := range entries {
		if e.IsDir() {
			return filepath.Join(home, "Versions", sessionID), nil
		}
	}
	return "", os.ErrNotExist
}

// Keep versions in private directories under the runtime home. The bridge
// may supply its own path, including a shared or symlinked directory.
func openVersions(home, id string, create bool) (*os.Root, error) {
	if !filepath.IsLocal(id) || filepath.Base(id) != id || id == "." {
		return nil, os.ErrInvalid
	}
	info, err := os.Lstat(home)
	if err != nil {
		return nil, err
	}
	if !info.IsDir() || !closedTo(home, info, 0022) || !ownedByMe(home, info) {
		return nil, os.ErrPermission
	}
	base, err := os.OpenRoot(home)
	if err != nil {
		return nil, err
	}
	defer base.Close()
	for _, name := range []string{"Versions", filepath.Join("Versions", id)} {
		if create {
			if err := base.Mkdir(name, 0700); err != nil && !errors.Is(err, os.ErrExist) {
				return nil, err
			}
		}
		info, err := base.Lstat(name)
		if err != nil {
			return nil, err
		}
		if !info.IsDir() || !closedTo(filepath.Join(home, name), info, 0077) {
			return nil, os.ErrPermission
		}
	}
	return base.OpenRoot("Versions")
}

const readOriginal = readNoFollow

func approvalPath(step Step) (string, error) {
	var arg struct {
		Path string `json:"file_path"`
	}
	if err := json.Unmarshal([]byte(step.Input), &arg); err != nil {
		return "", err
	}
	if strings.ContainsRune(arg.Path, 0) || !filepath.IsAbs(arg.Path) || filepath.Clean(arg.Path) != arg.Path {
		return "", fmt.Errorf("expected an absolute file path")
	}
	return arg.Path, nil
}

// The host can read an outside file only after the user approves its exact
// path. A request from the plugin alone never grants such access.
func (s *Session) backupApproved(step Step) error {
	if step.Tool != "edit" && step.Tool != "write" {
		return nil
	}
	path, err := approvalPath(step)
	if err != nil {
		return err
	}
	src, err := s.cfg.openOriginal(path)
	if errors.Is(err, os.ErrNotExist) && step.Tool == "write" {
		return nil
	}
	if err != nil {
		return err
	}
	defer src.Close()
	if s.p.versions {
		if rel, err := filepath.Rel(s.cfg.Dir, path); err == nil && filepath.IsLocal(rel) {
			return nil // the write-intent hook will save it
		}
	}
	return s.saveVersion(src)
}

// An approval for a path in the task folder never grants access through a
// link to an outside file. Only an unconfined caller can name it explicitly.
func (c Config) openOriginal(path string) (*os.File, error) {
	rel, err := filepath.Rel(c.Dir, path)
	if err != nil {
		return nil, err
	}
	if !filepath.IsLocal(rel) {
		if c.confined() {
			return nil, os.ErrPermission
		}
		return os.OpenFile(path, readOriginal, 0)
	}
	dir, err := os.OpenRoot(c.Dir)
	if err != nil {
		return nil, err
	}
	defer dir.Close()
	return dir.OpenFile(rel, readOriginal, 0)
}

// The SDK waits at its write-intent hook until the host confirms the copy.
// Fail closed on Stop, a failed backup, or a path outside the task folder.
func (s *Session) backupIntent(params json.RawMessage) {
	var req struct{ ID, Path string }
	if json.Unmarshal(params, &req) != nil || req.ID == "" {
		return
	}
	reply := "deny"
	state := s.Snapshot().State
	if s.p.versions && (state == Working || state == Asking) && s.backupErr == nil {
		if err := s.backupLocal(req.Path); err != nil {
			s.backupErr = &turnError{ReasonVersion, err.Error()}
		} else if s.Snapshot().State != Stopping {
			reply = "ok"
		}
	}
	_, _ = s.p.plugin(time.Second, "saved", req.ID, reply)
}

func (s *Session) backupLocal(path string) error {
	if !fs.ValidPath(path) || path == "." {
		return os.ErrInvalid
	}
	dir, err := os.OpenRoot(s.cfg.Dir)
	if err != nil {
		return err
	}
	defer dir.Close()
	src, err := dir.OpenFile(path, readOriginal, 0)
	if err != nil {
		return err
	}
	defer src.Close()
	return s.saveVersion(src)
}

func (s *Session) saveVersion(src *os.File) error {
	if err := checkBackupPath(src.Name(), false); err != nil {
		return err
	}
	info, err := src.Stat()
	if err != nil {
		return err
	}
	if !info.Mode().IsRegular() || info.Size() > 256<<20 {
		return fmt.Errorf("expected a regular file of at most 256 MiB")
	}
	dir, err := os.OpenRoot(s.cfg.Dir)
	if err != nil {
		return err
	}
	defer dir.Close()
	if err := separateFolders(dir, s.cfg.Home); err != nil {
		return err
	}
	id := s.Snapshot().ID
	root, err := openVersions(s.cfg.Home, id, true)
	if err != nil {
		return err
	}
	defer root.Close()
	parent := strings.Trim(filepath.Base(filepath.Dir(src.Name())), "/")
	folder := filepath.Join(id, fmt.Sprintf("%s %.40s %s", time.Now().Format("2006-01-02 15-04-05.000000"), parent, rand.Text()[:8]))
	if err := root.Mkdir(folder, 0700); err != nil {
		return err
	}
	name := filepath.Join(folder, info.Name())
	dst, err := root.OpenFile(name, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
	if err != nil {
		return errors.Join(err, root.Remove(folder))
	}
	_, err = io.CopyN(dst, src, info.Size())
	after, statErr := src.Stat()
	if statErr == nil && (info.Size() != after.Size() || !info.ModTime().Equal(after.ModTime())) {
		statErr = errors.New("file changed during backup")
	}
	if err = errors.Join(err, statErr, dst.Sync(), dst.Close()); err == nil {
		err = checkVersionSpace(root)
	}
	if err != nil {
		return errors.Join(err, root.Remove(name), root.Remove(folder))
	}
	s.update(func(now *Snapshot) { now.HasVersions = true })
	return nil
}

// Count this copy too, before granting the write. Concurrent conversations
// cannot both spend the same space. Never evict an earlier copy.
func checkVersionSpace(root *os.Root) error {
	var left int64 = 1 << 30
	return fs.WalkDir(root.FS(), ".", func(_ string, e fs.DirEntry, err error) error {
		if err != nil || e.IsDir() {
			return err
		}
		stat, err := e.Info()
		if err != nil {
			return err
		}
		left -= stat.Size()
		if left < 0 {
			return errors.New("file versions would exceed 1 GiB")
		}
		return nil
	})
}
