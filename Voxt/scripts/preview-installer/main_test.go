package main

import (
	"archive/zip"
	"bytes"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"testing"
)

func setup(t *testing.T, data string, extra ...string) (string, []string) {
	t.Helper()
	temp := t.TempDir()
	dir := filepath.Join(temp, "Voxt Preview")
	pkg, rm := filepath.Join(temp, "inputs.zip"), filepath.Join(temp, "Uninstall.exe")
	var raw bytes.Buffer
	z := zip.NewWriter(&raw)
	names := []string{exe, "voxtnew-helper.exe", "omni/voxt-runtime.json", "sglive/python.exe", "LICENSE", "NOTICE", "doc/中文.txt"}
	for _, name := range append(names, extra...) {
		w, err := z.Create(name)
		if err != nil {
			t.Fatal(err)
		}
		if _, err = w.Write([]byte(data)); err != nil {
			t.Fatal(err)
		}
	}
	if err := z.Close(); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(pkg, raw.Bytes(), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(rm, []byte("uninstaller"), 0600); err != nil {
		t.Fatal(err)
	}
	sum, err := digest(bytes.NewReader(raw.Bytes()))
	if err != nil {
		t.Fatal(err)
	}
	return dir, []string{"install", dir, "test", pkg, sum, rm}
}

func checkBytes(t *testing.T, path, want string) {
	t.Helper()
	got, err := os.ReadFile(path)
	if err != nil || string(got) != want {
		t.Fatalf("%s: %q %v", path, got, err)
	}
}

func TestUpgradeAndRemove(t *testing.T) {
	dir, install := setup(t, "old")
	_, upgrade := setup(t, "new")
	upgrade[1] = dir
	path := filepath.Join(dir, "app", exe)
	for _, args := range [][]string{install, install} {
		if err := run(args); err != nil {
			t.Fatal(err)
		}
		checkBytes(t, path, "old")
	}
	// The old release had no version field. A failed update must not stamp it.
	oldVersion := releaseVersion
	t.Cleanup(func() { releaseVersion = oldVersion })
	releaseVersion = "2.2.1-beta.20261231.03"
	checkVersion := func(want string) {
		t.Helper()
		raw, err := os.ReadFile(filepath.Join(dir, "app", receipt))
		if err != nil {
			t.Fatal(err)
		}
		var installed inventory
		if err := json.Unmarshal(raw, &installed); err != nil || installed.Version != want {
			t.Fatalf("installed version %q, want %q: %v", installed.Version, want, err)
		}
	}
	damaged := append([]string(nil), upgrade...)
	damaged[4] = "broken"
	if err := run(damaged); !errors.Is(err, errPayload) {
		t.Fatalf("corrupt archive accepted: %v", err)
	}
	checkBytes(t, path, "old")
	checkVersion("")
	if err := run(upgrade); err != nil {
		t.Fatal(err)
	}
	checkBytes(t, path, "new")
	checkVersion(releaseVersion)
	checkBytes(t, filepath.Join(dir, "app", "doc", "中文.txt"), "new")
	if err := run([]string{"remove", dir, "user"}); !errors.Is(err, errPath) {
		t.Fatal("sandbox can impersonate a user install")
	}
	if err := run([]string{"remove", dir, "test"}); err != nil {
		t.Fatal(err)
	}
	items, err := os.ReadDir(dir)
	if err != nil || len(items) != 0 {
		t.Fatal("leftovers", items, err)
	}
}

func TestPreserveUnexpectedFiles(t *testing.T) {
	for _, p := range []string{"memo", "app/memo", "app/doc/memo", "app/doc/中文.txt", "app/.voxt-preview.json"} {
		t.Run(p, func(t *testing.T) {
			dir, args := setup(t, "old")
			if err := run(args); err != nil {
				t.Fatal(err)
			}
			file := filepath.Join(dir, filepath.FromSlash(p))
			if err := os.WriteFile(file, []byte("mine"), 0600); err != nil {
				t.Fatal(err)
			}
			for _, attempt := range [][]string{args, {"remove", dir, "test"}} {
				if err := run(attempt); err == nil {
					t.Fatal("unexpected change ignored")
				}
				checkBytes(t, file, "mine")
				checkBytes(t, filepath.Join(dir, "app", exe), "old")
			}
		})
	}
}

func TestRejectForeignInstallAndTraversal(t *testing.T) {
	dir, args := setup(t, "new")
	if err := os.MkdirAll(filepath.Join(dir, "app"), 0700); err != nil {
		t.Fatal(err)
	}
	if err := run(args); !errors.Is(err, errForeign) {
		t.Fatal("missing receipt", err)
	}
	for _, extra := range []string{"../memo", "/root", "a/../../b", "C:/windows", "A\\B", "dir./item", "doc/a:meta", "doc/other ", "voxt preview.EXE", uninstall, receipt} {
		d, unsafe := setup(t, "new", extra)
		if err := run(unsafe); err == nil {
			t.Errorf("accepted %s", extra)
		}
		if files, err := os.ReadDir(d); err != nil || len(files) != 0 {
			t.Errorf("leftovers: %v %v", files, err)
		}
	}
}
