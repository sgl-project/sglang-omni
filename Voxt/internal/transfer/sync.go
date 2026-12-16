package transfer

import (
	"context"
	"crypto/rand"
	"crypto/subtle"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
)

const extension = ".voxtsync"

func disjoint(a, b string) bool {
	sep := string(filepath.Separator)
	af := strings.TrimSuffix(strings.ToLower(filepath.Clean(a)), sep) + sep
	bf := strings.TrimSuffix(strings.ToLower(filepath.Clean(b)), sep) + sep
	if strings.HasPrefix(af, bf) || strings.HasPrefix(bf, af) {
		return false
	}
	// A drive alias or mounted directory can refer to the same place
	// without looking like a symbolic link. Check real identities too.
	return outsideTree(a, b) && outsideTree(b, a)
}

func outsideTree(root, candidate string) bool {
	parent, err := os.Stat(root)
	if err != nil {
		return errors.Is(err, os.ErrNotExist)
	}
	for {
		node, err := os.Stat(candidate)
		if err != nil && !errors.Is(err, os.ErrNotExist) || err == nil && os.SameFile(parent, node) {
			return false
		}
		next := filepath.Dir(candidate)
		if next == candidate {
			return true
		}
		candidate = next
	}
}

// projectedPath resolves the existing part of a target before it is
// created. A missing cloud mount may come back after the move.
func projectedPath(path string) (string, error) {
	dir, err := filepath.Abs(path)
	if err != nil {
		return "", err
	}
	var suffix string
	for {
		if _, err := os.Lstat(dir); err == nil {
			real, err := filepath.EvalSymlinks(dir)
			if err != nil {
				return "", err
			}
			return filepath.Join(real, suffix), nil
		} else if !errors.Is(err, os.ErrNotExist) || filepath.Dir(dir) == dir {
			return "", err
		}
		suffix = filepath.Join(filepath.Base(dir), suffix)
		dir = filepath.Dir(dir)
	}
}

// CheckMove rejects moving the entire private library into the shared
// folder, including through a symlink, before any file is copied.
func CheckMove(target, folder string) error {
	if folder == "" {
		return nil
	}
	to, err := projectedPath(target)
	if err != nil {
		return errors.Join(ErrFolder, err)
	}
	shared, err := projectedPath(folder)
	if err != nil || !disjoint(to, shared) {
		return errors.Join(ErrFolder, err)
	}
	return nil
}

func checkedFolder(db, folder string) (string, error) {
	if strings.TrimSpace(folder) == "" {
		return "", ErrFolder
	}
	abs, err := filepath.Abs(folder)
	if err != nil {
		return "", err
	}
	folder, err = filepath.EvalSymlinks(abs)
	if err != nil {
		return "", errors.Join(ErrFolder, err)
	}
	info, err := os.Stat(folder)
	if err != nil || !info.IsDir() {
		return "", ErrFolder
	}
	local, err := filepath.Abs(filepath.Dir(db))
	if err != nil {
		return "", err
	}
	local, err = filepath.EvalSymlinks(local)
	if err != nil {
		return "", err
	}
	if !disjoint(local, folder) {
		return "", ErrFolder
	}
	return folder, nil
}

type folderFile struct {
	name, id, hash string
	raw            []byte
}

func readFolder(ctx context.Context, folder string) ([]folderFile, error) {
	entries, err := os.ReadDir(folder)
	if err != nil {
		return nil, err
	}
	var files []folderFile
	size := 0
	for _, f := range entries {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if !strings.EqualFold(filepath.Ext(f.Name()), extension) {
			continue
		}
		id := strings.TrimSuffix(f.Name(), extension)
		if !validDevice(id) {
			return nil, ErrFork
		}
		if len(files) >= maxDevices {
			return nil, errors.New("too many sync devices")
		}
		data, err := readBounded(filepath.Join(folder, f.Name()), 2*MaxBytes)
		if err != nil {
			return nil, err
		}
		size += len(data)
		if size > 4*MaxBytes {
			return nil, errors.New("sync folder is too large")
		}
		files = append(files, folderFile{f.Name(), id, digest(data), data})
	}
	return files, nil
}

func contents(files []folderFile) string {
	var values []string
	for _, f := range files {
		values = append(values, f.name, f.hash)
	}
	return digest(marshal(values))
}

type work struct {
	s            syncState
	req          SyncRequest
	result       SyncResult
	dir, state   string
	key          []byte
	files        []folderFile
	packets      map[string]packet
	own          string
	initial      bool
	refreshPeers bool
}

func (w *work) unlock() error {
	w.state = "sync-" + digest([]byte(w.req.Folder))[:24]
	err := loadPrivate(w.dir, w.state, w.key, &w.s)
	if errors.Is(err, os.ErrNotExist) {
		w.initial = true
		w.s = syncState{Device: randomID(), Peers: map[string]head{}, Entries: map[string]*entry{}, Salt: make([]byte, saltSize)}
		rand.Read(w.s.Salt)
	} else if err != nil {
		return err
	}
	verifier, err := keyFor(w.req.Password, w.s.Salt)
	if err != nil {
		return err
	}
	defer clear(verifier)
	if w.initial {
		w.s.Verifier = []byte(digest(verifier))
	} else if subtle.ConstantTimeCompare([]byte(digest(verifier)), w.s.Verifier) != 1 {
		return ErrPassword
	}
	if !validDevice(w.s.Device) || w.s.Counter >= 1<<62 {
		return ErrFork
	}
	w.result.DeviceID = w.s.Device
	return nil
}

func (w *work) readPeers(ctx context.Context) error {
	s := &w.s
	req := w.req
	for _, f := range w.files {
		if err := ctx.Err(); err != nil {
			return err
		}
		if f.id == s.Device {
			w.own = f.hash
			if f.hash == s.Sent.Digest {
				continue
			}
			p, err := parsePacket(f.raw, req.Password, f.id)
			if err != nil {
				return err
			}
			if p.Doc.Revision >= s.Sent.Revision {
				return ErrFork
			}
			continue
		}
		prev, known := s.Peers[f.id]
		device := Device{f.id, prev.Platform, prev.Revision, slices.Contains(req.Ignored, f.id)}
		if device.Ignored {
			delete(s.Peers, f.id)
			w.result.Devices = append(w.result.Devices, device)
			continue
		}
		if !w.refreshPeers && f.hash == prev.Digest && slices.Equal(s.Sections, req.Options.Sections) && req.Mode != Send {
			w.result.Devices = append(w.result.Devices, device)
			continue
		}
		p, err := w.peerPacket(f)
		if err != nil {
			return fmt.Errorf("device %.8s: %w", f.id, err)
		}
		device.Platform = p.Doc.SourcePlatform
		device.Revision = p.Doc.Revision
		w.result.Devices = append(w.result.Devices, device)
		if req.Mode == Send {
			continue
		}
		if known && prev.Revision > p.Doc.Revision {
			continue
		}
		if known && prev.Revision == p.Doc.Revision && prev.Digest != f.hash {
			return ErrFork
		}
		if err := s.receive(p, req.Options, &w.result, req.Mode == Receive); err != nil {
			return err
		}
		s.Peers[f.id] = head{p.Doc.Revision, f.hash, p.Doc.SourcePlatform}
	}
	return nil
}

func (w *work) run(ctx context.Context, db string) error {
	raw, err := Read(ctx, db)
	if err != nil {
		return err
	}
	if err = w.recover(raw); err != nil {
		return err
	}
	if err = w.unlock(); err != nil {
		return err
	}
	s := &w.s
	req := w.req
	src, err := Export(raw, Source{Sections: req.Options.Sections, Platform: req.Options.Platform, Version: req.SourceVersion})
	if err != nil {
		return err
	}
	w.files, err = readFolder(ctx, req.Folder)
	if err != nil {
		return err
	}
	if err := w.selectLegacy(ctx, raw); err != nil {
		return err
	}
	req = w.req
	basis := contents(w.files)
	w.result.Token = digest(marshal([]any{fingerprint(raw), basis, s.Counter, req.Folder, req.Mode, req.SourceVersion, req.Options.Sections, req.Options.Profile, req.Ignored}))
	if req.Expect != "" && req.Expect != w.result.Token {
		return ErrStale
	}
	projectProfile(&src, req.Options.Profile)
	if err := s.scan(src); err != nil {
		return err
	}
	if err := w.readPeers(ctx); err != nil {
		return err
	}
	if req.Mode == Send {
		// Pending projections from an older two-way run must not apply while sending only.
		for k, e := range s.Entries {
			if e.Pending {
				delete(s.Entries, k)
			}
		}
		if err := s.scan(src); err != nil {
			return err
		}
		s.Peers = map[string]head{}
	}
	plan, err := s.planChanges(raw, src, req.Options, &w.result)
	if err != nil {
		return err
	}
	if req.Mode == Send && plan.Changed() {
		return errors.New("send mode cannot apply local changes")
	}
	w.result.Plan = plan
	w.result.Changes = plan.Changes
	w.result.Revision = s.Counter
	if req.Mode != Receive {
		for _, entry := range s.Entries {
			if !slices.Contains(src.Sections, entry.Wire.Section()) {
				continue
			}
			if entry.Removed {
				w.result.Deletions++
			} else {
				w.result.Shared++
			}
		}
	}
	if req.Review != "" && req.Review != plan.Token {
		return ErrStale
	}
	if plan.blocked() {
		return ErrConflict
	}
	if req.PreviewOnly {
		return nil
	}
	var output []byte
	if req.Mode != Receive {
		p, body, err := s.outgoing(src)
		if err != nil {
			return err
		}
		if body != s.LastBody || w.own != s.Sent.Digest {
			b := marshal(p)
			if len(b) > 2*MaxBytes-1024 {
				return errors.New("sync packet is too large")
			}
			output, err = seal(b, req.Password)
			if err != nil {
				return err
			}
			s.Sent = head{p.Doc.Revision, digest(output), p.Doc.SourcePlatform}
			s.LastBody = body
		}
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if err := checkUnchanged(ctx, req.Folder, basis); err != nil {
		return err
	}
	if next, err := Read(ctx, db); err != nil {
		return err
	} else if fingerprint(next) != fingerprint(raw) {
		return ErrStale
	}
	if !plan.Changed() && len(output) == 0 && !w.initial && s.LastConfig.Version != 0 &&
		fingerprint(s.LastConfig) == fingerprint(raw) && slices.Equal(s.Sections, req.Options.Sections) {
		var prev syncState
		if err := loadPrivate(w.dir, w.state, w.key, &prev); err != nil {
			return err
		}
		if digest(marshal(prev)) == digest(marshal(s)) {
			return nil
		}
	}
	previous := s.LastConfig
	s.LastConfig = plan.After
	s.Sections = slices.Clone(req.Options.Sections)
	s.Counter++
	w.result.Revision = s.Counter
	// Stage the next state separately. A failed DB transaction leaves
	// the committed state and any outgoing file intact.
	stage := w.state + ".next"
	if err := savePrivate(w.dir, stage, w.key, s); err != nil {
		return err
	}
	rollback := func(cause error) error { return errors.Join(cause, os.Remove(filepath.Join(w.dir, stage))) }
	if plan.Changed() {
		apply := func() error {
			var e error
			w.result.Result, e = commit(ctx, db, w.dir, w.key, plan)
			return e
		}
		if req.Apply != nil {
			err = req.Apply(plan, apply)
		} else {
			err = apply()
		}
		if err != nil {
			return rollback(err)
		}
	} else if previous.Version != 0 && len(output) > 0 && fingerprint(previous) != fingerprint(raw) {
		if w.result.Backup, err = archive(w.dir, w.key, previous); err != nil {
			return rollback(err)
		}
		if err := trim(w.dir); err != nil {
			w.result.Warning = "history-cleanup"
		}
	}
	if err := savePrivate(w.dir, w.state, w.key, s); err != nil {
		return err
	}
	if err := os.Remove(filepath.Join(w.dir, stage)); err != nil {
		return err
	}
	if len(output) > 0 {
		path := filepath.Join(req.Folder, s.Device+extension)
		if err := checkUnchanged(ctx, req.Folder, basis); err != nil {
			return err
		}
		if err := atomicWrite(path, output); err != nil {
			return err
		}
		w.result.Published = true
	}
	return nil
}

func checkUnchanged(ctx context.Context, folder, basis string) error {
	files, err := readFolder(ctx, folder)
	if err != nil {
		return err
	}
	if contents(files) != basis {
		return ErrStale
	}
	return nil
}

// Sync performs one authenticated exchange. A conflict suspends the entire
// transaction, including the publication, until its inputs are reviewed.
func Sync(ctx context.Context, db string, req SyncRequest) (SyncResult, error) {
	folder, err := checkedFolder(db, req.Folder)
	if err != nil {
		return SyncResult{}, err
	}
	req.Folder = folder
	if req.Mode == "" {
		req.Mode = Both
	}
	if !slices.Contains([]string{Both, Send, Receive}, req.Mode) {
		return SyncResult{}, errors.New("unknown sync direction")
	}
	if req.Options.Sections == nil {
		req.Options.Sections = Defaults
	}
	if err := validateSections(req.Options.Sections); err != nil {
		return SyncResult{}, err
	}
	w := work{req: req}
	err = locked(db, func(dir string, key []byte) error {
		w.dir = dir
		w.key = key
		return w.run(ctx, db)
	})
	return w.result, err
}

func (w *work) recover(raw Data) error {
	name := "sync-" + digest([]byte(w.req.Folder))[:24]
	stage := name + ".next"
	var next syncState
	err := loadPrivate(w.dir, stage, w.key, &next)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	if fingerprint(next.LastConfig) == fingerprint(raw) {
		if err := savePrivate(w.dir, name, w.key, &next); err != nil {
			return err
		}
	}
	return os.Remove(filepath.Join(w.dir, stage))
}
