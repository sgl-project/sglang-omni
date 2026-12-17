package transfer

import (
	"bytes"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"testing"
)

func TestMain(m *testing.M) {
	root, err := os.MkdirTemp("", "voxt-transfer-home-")
	if err != nil {
		panic(err)
	}
	for _, k := range []string{"HOME", "XDG_CONFIG_HOME", "AppData"} {
		if err := os.Setenv(k, root); err != nil {
			panic(err)
		}
	}
	code := m.Run()
	if err := os.RemoveAll(root); err != nil {
		panic(err)
	}
	os.Exit(code)
}

func TestPrivateRecoveryKeyIsOutsideLibrary(t *testing.T) {
	db := sampleDB(t)
	account := NewAccount()
	config := PreferencesFile{Mode: Both, Folder: t.TempDir(), Account: account, Sections: []string{Prompts}, Enabled: true}
	if err := SavePreferences(db, config); err != nil {
		t.Fatal(err)
	}
	dir := stateDir(db)
	if _, err := os.Lstat(filepath.Join(dir, "device.key")); !errors.Is(err, os.ErrNotExist) {
		t.Fatal("raw recovery key was stored with ciphertext")
	}
	ref, err := os.ReadFile(filepath.Join(dir, "key-id"))
	if err != nil || !validDevice(string(ref)) {
		t.Fatal("missing local key reference", err)
	}
	var raw []byte
	if err := locked(db, func(_ string, key []byte) error { raw = bytes.Clone(key); return nil }); err != nil {
		t.Fatal(err)
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	for _, entry := range entries {
		b, err := os.ReadFile(filepath.Join(dir, entry.Name()))
		if err != nil || bytes.Contains(b, raw) {
			t.Fatal("unsafe local state", entry.Name(), err)
		}
	}
	// A different user profile must neither unlock nor silently replace an existing key.
	t.Run("copied folder", func(t *testing.T) {
		home := t.TempDir()
		for _, env := range []string{"HOME", "XDG_CONFIG_HOME", "AppData"} {
			t.Setenv(env, home)
		}
		if _, err := LoadPreferences(db); err == nil {
			t.Fatal("opened preferences without the original key")
		}
		if err := SavePreferences(db, PreferencesFile{}); err == nil {
			t.Fatal("replaced an unavailable key")
		}
	})
	if p, err := LoadPreferences(db); err != nil || p.Account != account || !p.Enabled {
		t.Fatal("original state was lost", err)
	}
	root, err := os.UserConfigDir()
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(root, "VoxtRecovery")
	if _, err := checkedFolder(db, path); !errors.Is(err, ErrFolder) {
		t.Fatal("accepted a key folder for sync", err)
	}
	if err := CheckMove(filepath.Join(path, "library"), config.Folder); !errors.Is(err, ErrFolder) {
		t.Fatal("accepted move into key folder", err)
	}
	if runtime.GOOS != "windows" {
		for _, file := range []string{path, filepath.Join(path, string(ref)+".key")} {
			info, err := os.Stat(file)
			if err != nil || info.Mode().Perm()&0077 != 0 {
				t.Fatal("loose key permissions", err)
			}
		}
		if err := os.Chmod(path, 0755); err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := os.Chmod(path, 0700); err != nil {
				t.Error(err)
			}
		})
		if _, err := LoadPreferences(db); err == nil {
			t.Fatal("accepted unsafe permissions")
		}
	}
}

func TestPrivateKeyMigrationVerifiesCopy(t *testing.T) {
	db := sampleDB(t)
	dir := stateDir(db)
	if err := privateFolder(dir); err != nil {
		t.Fatal(err)
	}
	legacy := filepath.Join(dir, "device.key")
	raw := bytes.Repeat([]byte{0xbd}, 32)
	if err := os.WriteFile(legacy, raw, 0600); err != nil {
		t.Fatal(err)
	}
	p := PreferencesFile{Mode: Send}
	if err := savePrivate(dir, "preferences", raw, p); err != nil {
		t.Fatal(err)
	}
	t.Run("unavailable key directory", func(t *testing.T) {
		root := t.TempDir()
		for _, env := range []string{"HOME", "XDG_CONFIG_HOME", "AppData"} {
			t.Setenv(env, root)
		}
		config, err := os.UserConfigDir()
		if err != nil {
			t.Fatal(err)
		}
		if err := os.MkdirAll(config, 0700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(config, "VoxtRecovery"), []byte("blocked"), 0600); err != nil {
			t.Fatal(err)
		}
		if _, err := LoadPreferences(db); err == nil {
			t.Fatal("migration accepted a blocked destination")
		}
		if b, err := os.ReadFile(legacy); err != nil || !bytes.Equal(b, raw) {
			t.Fatal("lost the original key on failure", err)
		}
	})
	for range 2 {
		if got, err := LoadPreferences(db); err != nil || got.Mode != Send {
			t.Fatal("migration changed preferences", err)
		}
	}
	if _, err := os.Lstat(legacy); !errors.Is(err, os.ErrNotExist) {
		t.Fatal("obsolete key remained next to ciphertext")
	}
	if err := os.WriteFile(legacy, bytes.Repeat([]byte{0xee}, 32), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadPreferences(db); err == nil {
		t.Fatal("discarded a mismatching legacy key")
	}
}
