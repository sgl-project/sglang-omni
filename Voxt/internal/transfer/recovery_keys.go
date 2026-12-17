package transfer

import (
	"bytes"
	"crypto/rand"
	"errors"
	"os"
	"path/filepath"
	"strings"
)

var ErrRecoveryKey = errors.New("local recovery key is unavailable or unsafe")

// Only a random reference moves with the database. Never put the key in a
// chosen library or transport folder, including through a filesystem alias.
func keyDirectory() (string, error) {
	root, err := os.UserConfigDir()
	if err != nil || !filepath.IsAbs(root) {
		return "", errors.Join(ErrRecoveryKey, err)
	}
	return filepath.Join(root, "VoxtRecovery"), nil
}

func separateFromKeys(path string) bool {
	dir, err := keyDirectory()
	if err != nil {
		return false
	}
	real, err := projectedPath(dir)
	return err == nil && disjoint(real, path)
}

func openKeyDirectory(dir string) (string, error) {
	root, err := keyDirectory()
	if err != nil {
		return "", err
	}
	local, err := projectedPath(filepath.Dir(dir))
	if err != nil || !separateFromKeys(local) {
		return "", errors.Join(ErrRecoveryKey, err)
	}
	if err := os.MkdirAll(filepath.Dir(root), 0700); err != nil {
		return "", err
	}
	if err := privateFolder(root); err != nil {
		return "", errors.Join(ErrRecoveryKey, err)
	}
	info, err := os.Lstat(root)
	if err != nil || !info.IsDir() || !userOnly(info) || !separateFromKeys(local) {
		return "", ErrRecoveryKey
	}
	return root, nil
}

func loadKey(path string) ([]byte, error) {
	info, err := os.Lstat(path)
	if err != nil || !info.Mode().IsRegular() || !userOnly(info) {
		return nil, errors.Join(ErrRecoveryKey, err)
	}
	raw, err := readBounded(path, 4096)
	if err != nil {
		return nil, err
	}
	key, err := unprotectKey(raw)
	if err != nil || len(key) != 32 {
		clear(key)
		return nil, errors.Join(ErrRecoveryKey, err)
	}
	return key, nil
}

// Publish the reference only after reading back the new key. An interrupted
// migration must still have at least one usable copy.
func storeKey(path, ref, id string, key []byte) (err error) {
	data, err := protectKey(key)
	if err != nil {
		return err
	}
	f, err := os.OpenFile(path, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	if err != nil {
		return err
	}
	defer func() {
		if err != nil {
			err = errors.Join(err, os.Remove(path))
		}
	}()
	if _, err = f.Write(data); err == nil {
		err = f.Sync()
	}
	if err = errors.Join(err, f.Close()); err != nil {
		return err
	}
	check, err := loadKey(path)
	if err != nil {
		return err
	}
	defer clear(check)
	if !bytes.Equal(key, check) {
		return ErrRecoveryKey
	}
	return atomicWrite(ref, []byte(id))
}

func recoveryKey(dir string) ([]byte, error) {
	root, err := openKeyDirectory(dir)
	if err != nil {
		return nil, err
	}
	ref := filepath.Join(dir, "key-id")
	legacy := filepath.Join(dir, "device.key")
	previous, err := readBounded(legacy, 32)
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return nil, err
	}
	if err == nil && len(previous) != 32 {
		clear(previous)
		return nil, ErrRecoveryKey
	}
	defer clear(previous)
	var key []byte
	raw, err := readBounded(ref, 32)
	switch {
	case errors.Is(err, os.ErrNotExist):
		if len(previous) == 0 {
			entries, err := os.ReadDir(dir)
			if err != nil {
				return nil, err
			}
			for _, entry := range entries {
				if entry.Name() != "lock" && !strings.HasPrefix(entry.Name(), ".voxt-write-") {
					return nil, ErrRecoveryKey
				}
			}
			key = make([]byte, 32)
			rand.Read(key)
		} else {
			key = bytes.Clone(previous)
		}
		id := randomID()
		err = storeKey(filepath.Join(root, id+".key"), ref, id, key)
	case err != nil:
		return nil, err
	case !validDevice(string(raw)):
		return nil, ErrRecoveryKey
	default:
		key, err = loadKey(filepath.Join(root, string(raw)+".key"))
	}
	if err == nil && len(previous) > 0 {
		if !bytes.Equal(key, previous) {
			err = ErrRecoveryKey
		} else {
			err = os.Remove(legacy)
		}
	}
	if err != nil {
		clear(key)
		return nil, err
	}
	return key, nil
}
