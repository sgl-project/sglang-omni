package transfer

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/appctx"
	"github.com/sgl-project/sglang-omni/Voxt/internal/snippet"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
)

const privateDir = ".voxt-sync"
const maxLocal = MaxBytes * 8

var historyName = regexp.MustCompile(`^[0-9]{8}T[0-9]{6}\.[0-9]{9}Z-[0-9a-f]{8}\.undo$`)
var ErrBusy = errors.New("another configuration operation is in progress")

func randomID() string {
	var data [16]byte
	rand.Read(data[:])
	return hex.EncodeToString(data[:])
}

func stateDir(db string) string {
	name := privateDir
	if filepath.Base(db) != DBName {
		name += "-" + digest([]byte(filepath.Base(db)))[:16]
	}
	return filepath.Join(filepath.Dir(db), name)
}

func privateFolder(dir string) error {
	if err := os.Mkdir(dir, 0700); err != nil && !errors.Is(err, os.ErrExist) {
		return err
	}
	st, err := os.Lstat(dir)
	if err != nil {
		return err
	}
	if !st.IsDir() || st.Mode()&os.ModeSymlink != 0 {
		return errors.New("unsafe local state folder")
	}
	return nil
}

func locked(db string, fn func(dir string, key []byte) error) (err error) {
	st, err := os.Lstat(db)
	if err != nil {
		return err
	}
	if !st.Mode().IsRegular() {
		return errors.New("expected a local database")
	}
	dir := stateDir(db)
	if err := privateFolder(dir); err != nil {
		return err
	}
	f, err := os.OpenFile(filepath.Join(dir, "lock"), os.O_CREATE|os.O_RDWR, 0600)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, f.Close()) }()
	if err = lockFile(f); err != nil {
		return fmt.Errorf("%w: %w", ErrBusy, err)
	}
	path := filepath.Join(dir, "device.key")
	key, err := readBounded(path, 32)
	if errors.Is(err, os.ErrNotExist) {
		entries, e := os.ReadDir(dir)
		if e != nil {
			return e
		}
		for _, entry := range entries {
			if entry.Name() != "lock" && !strings.HasPrefix(entry.Name(), ".voxt-write-") {
				return errors.New("private recovery key is missing")
			}
		}
		key = make([]byte, 32)
		rand.Read(key)
		err = atomicWrite(path, key)
	}
	if err != nil {
		return err
	}
	if len(key) != 32 {
		return errors.New("invalid recovery key")
	}
	defer clear(key)
	return fn(dir, key)
}

func savePrivate(dir, name string, key []byte, value any) error {
	b := marshal(value)
	if len(b) == 0 || len(b) > maxLocal-1024 {
		return errors.New("invalid recovery state or size")
	}
	encrypted, err := encrypt(b, key, []byte("VOXT-LOCAL-1\n"+name+"\n"))
	if err != nil {
		return err
	}
	return atomicWrite(filepath.Join(dir, name), encrypted)
}

func loadPrivate(dir, name string, key []byte, dest any) error {
	b, err := readBounded(filepath.Join(dir, name), maxLocal)
	if err != nil {
		return err
	}
	b, err = decrypt(b, key, []byte("VOXT-LOCAL-1\n"+name+"\n"))
	if err != nil {
		return err
	}
	return decode(b, dest)
}

type Version struct {
	ID      string    `json:"id"`
	Created time.Time `json:"created"`
}

func versions(dir string) ([]Version, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	var out []Version
	for _, f := range entries {
		if !historyName.MatchString(f.Name()) || !f.Type().IsRegular() {
			continue
		}
		stamp, err := time.Parse("20060102T150405.000000000Z", f.Name()[:26])
		if err != nil {
			return nil, err
		}
		out = append(out, Version{f.Name(), stamp})
	}
	slices.Reverse(out)
	return out, nil
}

func History(db string) ([]Version, error) {
	dir := stateDir(db)
	out, err := versions(dir)
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	return out, err
}

func archive(dir string, key []byte, before Data) (string, error) {
	name := time.Now().UTC().Format("20060102T150405.000000000Z") + "-" + randomID()[:8] + ".undo"
	if err := savePrivate(dir, name, key, before); err != nil {
		return "", err
	}
	var verify Data
	err := loadPrivate(dir, name, key, &verify)
	if err == nil && fingerprint(before) != fingerprint(verify) {
		err = errors.New("backup verification failed")
	}
	if err != nil {
		return "", errors.Join(err, os.Remove(filepath.Join(dir, name)))
	}
	return name, nil
}

func trim(dir string) error {
	list, err := versions(dir)
	if err != nil {
		return err
	}
	for _, v := range list[min(len(list), MaxVersions):] {
		if err := os.Remove(filepath.Join(dir, v.ID)); err != nil {
			return err
		}
	}
	return nil
}

type Result struct {
	Backup  string `json:"backup,omitempty"`
	Changed bool   `json:"changed"`
	Warning string `json:"warning,omitempty"`
}

func Commit(ctx context.Context, db string, p Plan) (Result, error) {
	var result Result
	err := locked(db, func(dir string, key []byte) error {
		var err error
		result, err = commit(ctx, db, dir, key, p)
		return err
	})
	return result, err
}

func commit(ctx context.Context, db, dir string, key []byte, p Plan) (Result, error) {
	var result Result
	if p.blocked() {
		return result, ErrConflict
	}
	if p.seal == "" || digest(marshal([]any{p.Token, p.Changes, fingerprint(p.Before), fingerprint(p.After)})) != p.seal {
		return result, ErrStale
	}
	for _, account := range p.recheck {
		if p.vacant == nil || !p.vacant(account) {
			return result, ErrStale
		}
	}
	if !p.Changed() {
		now, err := Read(ctx, db)
		if err != nil {
			return result, err
		}
		if fingerprint(now) != fingerprint(p.Before) {
			return result, ErrStale
		}
		return result, nil
	}
	if len(marshal(p.After)) > MaxBytes*2 {
		return result, errors.New("merged configuration is too large")
	}
	id, err := archive(dir, key, p.Before)
	if err != nil {
		return result, err
	}
	if err = sqlitestore.ApplyTransfer(ctx, db, p.Before, p.After); err != nil {
		return result, errors.Join(err, os.Remove(filepath.Join(dir, id)))
	}
	result.Backup = id
	result.Changed = true
	if err := trim(dir); err != nil {
		result.Warning = "history-cleanup"
	}
	return result, nil
}

// Restore only portable fields in the settings document. An old snapshot
// must never roll back today's local microphone, paths or privacy choices.
func RestorePlan(ctx context.Context, db, id string, opt Options) (Plan, error) {
	if !historyName.MatchString(id) {
		return Plan{}, errors.New("invalid version")
	}
	var old Data
	if err := locked(db, func(dir string, key []byte) error { return loadPrivate(dir, id, key, &old) }); err != nil {
		return Plan{}, err
	}
	live, err := Read(ctx, db)
	if err != nil {
		return Plan{}, err
	}
	src, err := readLocal(old)
	if err != nil {
		return Plan{}, err
	}
	dst, err := readLocal(live)
	if err != nil {
		return Plan{}, err
	}
	if old.Version != live.Version || src.version != dst.version {
		return Plan{}, errors.New("cannot restore across a database upgrade")
	}
	for k, f := range fields {
		if f.min <= src.version {
			dst.set(k, get(src.root, k))
		}
	}
	for _, k := range keyPaths {
		dst.set(k, get(src.root, k))
	}
	b := &builder{l: dst, opt: opt}
	b.restoreServices(src)
	dst.data.Terms = old.Terms
	dst.data.Profiles = old.Profiles
	for _, k := range []string{appctx.Key, snippet.Key} {
		if v, ok := old.Docs[k]; ok {
			dst.data.Docs[k] = v
		} else {
			delete(dst.data.Docs, k)
		}
	}
	after, err := dst.finish()
	if err != nil {
		return Plan{}, err
	}
	p := Plan{Before: live, After: after, Changes: b.plan.Changes, vacant: opt.Vacant, recheck: b.plan.recheck}
	if err := p.restoreDiff(); err != nil {
		return Plan{}, err
	}
	p.sign(id)
	return p, nil
}
