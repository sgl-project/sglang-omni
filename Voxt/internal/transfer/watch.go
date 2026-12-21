package transfer

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/appctx"
)

// Gate coalesces rapid changes without looking at the contents of every
// dictionary entry or deriving an encryption key in each poll.
type Gate struct {
	previous string
	pending  time.Time
}

func (g *Gate) Due(stamp string, now time.Time) bool {
	if g.previous == "" {
		g.previous = stamp
		return true
	}
	if g.previous != stamp {
		g.previous = stamp
		g.pending = now.Add(QuietPeriod)
		return false
	}
	if g.pending.IsZero() || now.Before(g.pending) {
		return false
	}
	g.pending = time.Time{}
	return true
}

func Stamp(db, folder string) (string, error) {
	var stats []any
	add := func(path string) error {
		st, err := os.Lstat(path)
		if err != nil {
			return err
		}
		stats = append(stats, filepath.Base(path), st.Size(), st.ModTime().UnixNano())
		return nil
	}
	if err := add(db); err != nil {
		return "", err
	}
	if err := add(db + "-wal"); err != nil && !errors.Is(err, os.ErrNotExist) {
		return "", err
	}
	files, err := os.ReadDir(folder)
	if err != nil {
		return "", err
	}
	for _, f := range files {
		if strings.EqualFold(filepath.Ext(f.Name()), extension) {
			if err := add(filepath.Join(folder, f.Name())); err != nil {
				return "", err
			}
		}
	}
	return digest(marshal(stats)), nil
}

// Watch runs an initial check, debounces edits and periodically checks
// content to catch files restored with the same timestamps.
func Watch(ctx context.Context, db, folder string, run func() error, notify func(error)) error {
	ticker := time.NewTicker(time.Second)
	defer ticker.Stop()
	var gate Gate
	var checked time.Time
	var last string
	for {
		now := time.Now()
		stamp, err := Stamp(db, folder)
		if err != nil {
			gate = Gate{}
		} else if gate.Due(stamp, now) || now.Sub(checked) > 5*time.Minute && gate.pending.IsZero() {
			checked = now
			err = run()
			if errors.Is(err, ErrBusy) || errors.Is(err, ErrStale) {
				gate.pending = now.Add(QuietPeriod)
			}
		} else {
			select {
			case <-ctx.Done():
				return ctx.Err()
			case <-ticker.C:
				continue
			}
		}
		if err != nil {
			if last != err.Error() && notify != nil {
				notify(err)
			}
			last = err.Error()
		} else {
			last = ""
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-ticker.C:
		}
	}
}

// Preferences are local only. The sync password lives separately in the OS
// secret store. These records never enter a library or a settings package.
type PreferencesFile struct {
	Folder   string
	Mode     string
	Sections []string
	Ignored  []string
	Enabled  bool
	Account  string
	Mappings map[string]appctx.App
}

func SavePreferences(db string, p PreferencesFile) error {
	if p.Enabled {
		dir, err := checkedFolder(db, p.Folder)
		if err != nil {
			return err
		}
		p.Folder = dir
		if !slices.Contains([]string{Both, Send, Receive}, p.Mode) || !validDevice(p.Account) {
			return errors.New("invalid sync preferences")
		}
		if err := validateSections(p.Sections); err != nil {
			return err
		}
	}
	return locked(db, func(dir string, key []byte) error { return savePrivate(dir, "preferences", key, p) })
}

// PauseAccount is a last resort if both the preferences lock and the OS
// credential store are unavailable. It can only disable the current account.
func PauseAccount(db, account string) error {
	if !validDevice(account) {
		return errors.New("invalid sync account")
	}
	dir := stateDir(db)
	if err := privateFolder(dir); err != nil {
		return err
	}
	return atomicWrite(filepath.Join(dir, "pause"), []byte(digest([]byte(account))))
}

func LoadPreferences(db string) (PreferencesFile, error) {
	var p PreferencesFile
	if _, err := os.Lstat(filepath.Join(stateDir(db), "preferences")); errors.Is(err, os.ErrNotExist) {
		return p, nil
	}
	err := locked(db, func(dir string, key []byte) error {
		if err := loadPrivate(dir, "preferences", key, &p); err != nil || !p.Enabled {
			return err
		}
		b, err := readBounded(filepath.Join(dir, "pause"), 128)
		if errors.Is(err, os.ErrNotExist) {
			return nil
		}
		if err == nil && string(b) == digest([]byte(p.Account)) {
			p.Enabled = false
		}
		return err
	})
	return p, err
}

func NewAccount() string { return randomID() }
