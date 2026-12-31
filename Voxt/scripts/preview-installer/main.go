// Command preview-installer is the per-user file transaction used by the
// local NSIS preview. It never opens a daily Voxt profile or runs the payload.
package main

import (
	"archive/zip"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
)

const (
	product   = "dev.hehehai.voxtnew.localpreview"
	exe       = "Voxt Preview.exe"
	uninstall = "Uninstall.exe"
	receipt   = ".voxt-preview.json"
)

var (
	releaseVersion string // Stamped by package-preview.py, absent from older receipts.

	errPath    = errors.New("choose the dedicated Voxt Preview directory")
	errForeign = errors.New("unexpected files or a different application")
	errChanged = errors.New("files have changed since installation")
	errBusy    = errors.New("close Voxt Preview before continuing")
	errPayload = errors.New("incomplete or damaged installer")
)

type inventory struct {
	ID      string
	Sandbox bool
	Version string `json:",omitempty"`
	Files   map[string]string
}

func main() {
	err := run(os.Args[1:])
	if err == nil {
		return
	}
	fmt.Fprintln(os.Stderr, err)
	for i, e := range []error{errPath, errForeign, errChanged, errBusy, errPayload} {
		if errors.Is(err, e) {
			os.Exit(20 + i)
		}
	}
	os.Exit(25)
}

func run(args []string) error {
	if len(args) < 3 || args[2] != "test" && args[2] != "user" {
		return errPath
	}
	dir, test := filepath.Clean(args[1]), args[2] == "test"
	if !filepath.IsAbs(dir) || filepath.Base(dir) != "Voxt Preview" || !test && !userPath(dir) {
		return errPath
	}
	install := args[0] == "install" && len(args) == 6
	if !install && (args[0] != "remove" || len(args) != 3) {
		return errPath
	}
	if install {
		if err := os.MkdirAll(dir, 0700); err != nil {
			return err
		}
	}
	if info, err := os.Lstat(dir); err != nil || !info.IsDir() || redirected(info) {
		return errPath
	}
	root, err := os.OpenRoot(dir)
	if err != nil {
		return err
	}
	defer root.Close()
	return transact(root, test, args[3:], receipt7251)
}

func transact(root *os.Root, test bool, payload []string, prior string) error {
	entries, err := fs.ReadDir(root.FS(), ".")
	if err != nil {
		return err
	}
	if len(entries) > 1 || len(entries) == 1 && (entries[0].Name() != "app" || !entries[0].IsDir()) {
		return errForeign
	}
	install := len(payload) != 0
	if !install {
		prior = "" // Uninstall never accepts anything outside the receipt.
	}
	var current *installation
	if len(entries) == 1 {
		current, err = owned(root, "app", test, prior)
		if err != nil {
			return err
		}
		if busy(filepath.Join(root.Name(), "app", exe)) {
			return errBusy
		}
	}
	if !install {
		if current == nil {
			return errForeign
		}
		return retire(root, "app", test)
	}
	return replace(root, current, test, payload[0], payload[1], payload[2])
}

func fileKey(name string) (string, error) {
	if !fs.ValidPath(name) || name == "." || strings.ContainsAny(name, "\\:") {
		return "", errPath
	}
	for _, part := range strings.Split(name, "/") {
		if strings.TrimRight(part, ". ") != part {
			return "", errPath
		}
	}
	local, err := filepath.Localize(name)
	if err != nil || !filepath.IsLocal(local) {
		return "", errPath
	}
	return local, nil
}

func digest(r io.Reader) (string, error) {
	h := sha256.New()
	if _, err := io.Copy(h, r); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

func put(root *os.Root, name string, src io.ReadCloser, inv *inventory) error {
	defer src.Close()
	key, err := fileKey(name)
	if err != nil || strings.EqualFold(name, receipt) {
		return errPath
	}
	if err = root.MkdirAll(filepath.Dir(key), 0700); err != nil {
		return err
	}
	out, err := root.OpenFile(key, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
	if err != nil {
		return err
	}
	sum, err := digest(io.TeeReader(src, out))
	if e := out.Close(); err == nil {
		err = e
	}
	if err != nil {
		return err
	}
	inv.Files[name] = sum
	return nil
}

// The digest is stamped into NSIS at build time. Verify it on the same
// open handle used for extraction, before moving any installed file.
func extract(root *os.Root, test bool, archive, expected, remover string) error {
	src, err := os.Open(archive)
	if err != nil {
		return err
	}
	defer src.Close()
	sum, err := digest(src)
	if err != nil || sum != expected {
		return errPayload
	}
	st, err := src.Stat()
	if err != nil {
		return err
	}
	payload, err := zip.NewReader(src, st.Size())
	if err != nil {
		return errPayload
	}
	inv := inventory{ID: product, Sandbox: test, Version: releaseVersion, Files: map[string]string{}}
	used := map[string]bool{strings.ToLower(uninstall): true}
	for _, entry := range payload.File {
		lower := strings.ToLower(entry.Name)
		if !entry.Mode().IsRegular() || used[lower] {
			return errPayload
		}
		used[lower] = true
		reader, err := entry.Open()
		if err != nil {
			return errPayload
		}
		if err = put(root, entry.Name, reader, &inv); err != nil {
			return err
		}
	}
	for _, file := range []string{exe, "voxtnew-helper.exe", "omni/voxt-runtime.json", "sglive/python.exe", "LICENSE", "NOTICE"} {
		if inv.Files[file] == "" {
			return errPayload
		}
	}
	un, err := os.Open(remover)
	if err != nil {
		return err
	}
	if err = put(root, uninstall, un, &inv); err != nil {
		return err
	}
	data, err := json.Marshal(inv)
	if err != nil {
		return err
	}
	return root.WriteFile(receipt, data, 0600)
}

// Do not move the previous installation until a complete new one exists.
// Only a brand-new, exclusively created staging directory is disposable.
func replace(root *os.Root, current *installation, test bool, archive, sum, remover string) error {
	const stage = ".incoming"
	if err := root.Mkdir(stage, 0700); err != nil {
		return err
	}
	defer root.RemoveAll(stage)
	next, err := root.OpenRoot(stage)
	if err != nil {
		return err
	}
	err = extract(next, test, archive, sum, remover)
	next.Close()
	if err != nil {
		return err
	}
	if current == nil {
		return root.Rename(stage, "app")
	}
	if err = activate(root, stage, current.generated); err != nil {
		return err
	}
	return retire(root, ".previous", test)
}

func activate(root *os.Root, stage string, generated bool) error {
	if err := root.Rename("app", ".previous"); err != nil {
		return errBusy
	}
	var err error
	if generated {
		err = activateWithBackup(root, stage)
	} else {
		err = root.Rename(stage, "app")
	}
	if err != nil {
		return errors.Join(err, root.Rename(".previous", "app"))
	}
	return nil
}

type installation struct {
	entries   []string
	generated bool
}

// Reparse points, additional files or changed bytes are never recursively
// removed. The receipt cannot introduce a delete target outside this tree:
// only names independently enumerated by WalkDir can be returned here.
func owned(root *os.Root, name string, test bool, prior string) (*installation, error) {
	st, err := root.Lstat(name)
	if err != nil || !st.IsDir() || redirected(st) {
		return nil, errForeign
	}
	dir, err := root.OpenRoot(name)
	if err != nil {
		return nil, err
	}
	defer dir.Close()
	st, err = dir.Lstat(receipt)
	if err != nil || !st.Mode().IsRegular() || redirected(st) || st.Size() > 16<<20 {
		return nil, errForeign
	}
	data, err := dir.ReadFile(receipt)
	var inv inventory
	if err != nil || json.Unmarshal(data, &inv) != nil || inv.ID != product || inv.Sandbox != test || inv.Files[exe] == "" || inv.Files[uninstall] == "" {
		return nil, errForeign
	}
	dirs := map[string]bool{".": true}
	for key := range inv.Files {
		if _, err := fileKey(key); err != nil {
			return nil, errForeign
		}
		for parent := filepath.Dir(filepath.FromSlash(key)); parent != "."; parent = filepath.Dir(parent) {
			dirs[filepath.ToSlash(parent)] = true
		}
	}
	var entries []string
	current := new(installation)
	err = fs.WalkDir(dir.FS(), ".", func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		info, err := d.Info()
		if err != nil || redirected(info) {
			return errForeign
		}
		if path == receipt {
			return nil
		}
		if path == generatedDir && d.IsDir() && !dirs[path] && prior != "" && matchesReceipt(data, prior) {
			if err := checkGenerated(dir, filepath.FromSlash(path)); err != nil {
				return err
			}
			current.generated = true
			return fs.SkipDir // Backed up separately, never added to the removal list.
		}
		if path != "." {
			entries = append(entries, filepath.Join(name, filepath.FromSlash(path)))
		}
		if d.IsDir() {
			if !dirs[path] {
				return errForeign
			}
			return nil
		}
		if !info.Mode().IsRegular() || inv.Files[path] == "" {
			return errForeign
		}
		f, err := dir.Open(filepath.FromSlash(path))
		if err != nil {
			return err
		}
		sum, err := digest(f)
		f.Close()
		if err != nil || sum != inv.Files[path] {
			return errChanged
		}
		delete(inv.Files, path)
		return nil
	})
	if err != nil {
		return nil, err
	}
	if len(inv.Files) != 0 {
		return nil, errChanged
	}
	slices.Reverse(entries)
	current.entries = append(entries, filepath.Join(name, receipt), name)
	return current, nil
}

func retire(root *os.Root, name string, test bool) error {
	current, err := owned(root, name, test, "")
	if err != nil {
		return err
	}
	for _, entry := range current.entries {
		if err = root.Remove(entry); err != nil {
			return err
		}
	}
	return nil
}
