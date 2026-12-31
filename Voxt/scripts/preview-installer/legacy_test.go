package main

import (
	"bytes"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func legacyFiles() map[string]string {
	friendly := func(module, name string) string {
		return "from enum import IntFlag\n\nimport comtypes.gen." + module + " as __wrapper_module__\nfrom comtypes.gen." + module +
			" import (\n    " + name + "\n)\n\n__all__ = [\n    '" + name + "'\n]\n\n"
	}
	wrapper := func(library, name string) string {
		return "# -*- coding: mbcs -*-\n\nfrom ctypes import *\n\ntypelib_path = 'C:\\\\Windows\\\\System32\\\\" + library +
			"'\n\n__all__ = [\n    '" + name + "'\n]\n\n_check_version('1.5.1', 1711956124.715930)\n\n"
	}
	return map[string]string{
		"__init__.py":           "# comtypes.gen package, directory for generated files.\n",
		"stdole.py":             friendly(oleModule, "IFont"),
		"UIAutomationClient.py": friendly(uiaModule, "IUIAutomation"),
		oleModule + ".py":       wrapper("stdole2.tlb", "IFont"),
		uiaModule + ".py":       wrapper("UIAutomationCore.dll", "IUIAutomation"),
	}
}

// Use the digest of a tiny installed fixture in place of the release's
// 6,804-file receipt. Production always passes the constant from legacy.go.
func oldPreview(t *testing.T) (root *os.Root, prior string, update []string, gen string) {
	t.Helper()
	dir, args := setup(t, "old", "sglive/Lib/site-packages/comtypes/client/__init__.py")
	if err := run(args); err != nil {
		t.Fatal(err)
	}
	root, err := os.OpenRoot(dir)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { root.Close() })
	data, err := root.ReadFile(filepath.Join("app", receipt))
	if err != nil {
		t.Fatal(err)
	}
	prior, err = digest(bytes.NewReader(data))
	if err != nil {
		t.Fatal(err)
	}
	gen = filepath.Join(dir, "app", filepath.FromSlash(generatedDir))
	if err := os.Mkdir(gen, 0700); err != nil {
		t.Fatal(err)
	}
	for name, data := range legacyFiles() {
		writeTestFile(t, filepath.Join(gen, name), strings.ReplaceAll(data, "\n", "\r\n"))
	}
	_, next := setup(t, "new", generatedDir+"/__init__.py")
	return root, prior, next[3:], gen
}

func writeTestFile(t *testing.T, file, data string) {
	t.Helper()
	if err := os.WriteFile(file, []byte(data), 0600); err != nil {
		t.Fatal(err)
	}
}

func backups(t *testing.T, root *os.Root, want int) []string {
	t.Helper()
	entries, err := os.ReadDir(filepath.Dir(root.Name()))
	if err != nil {
		t.Fatal(err)
	}
	var paths []string
	for _, entry := range entries {
		if strings.HasPrefix(entry.Name(), backupPrefix) {
			paths = append(paths, filepath.Join(filepath.Dir(root.Name()), entry.Name()))
		}
	}
	if len(paths) != want {
		t.Fatalf("got backups %v, want %d", paths, want)
	}
	return paths
}

func verifyOriginals(t *testing.T, gen string) {
	t.Helper()
	for name, data := range legacyFiles() {
		checkBytes(t, filepath.Join(gen, name), strings.ReplaceAll(data, "\n", "\r\n"))
	}
}

func TestLegacyUpgrade(t *testing.T) {
	for _, sandbox := range []bool{true, false} {
		t.Run(map[bool]string{true: "sandbox", false: "user receipt"}[sandbox], func(t *testing.T) {
			root, prior, next, gen := oldPreview(t)
			if !sandbox {
				path := filepath.Join(root.Name(), "app", receipt)
				data, err := os.ReadFile(path)
				if err != nil {
					t.Fatal(err)
				}
				writeTestFile(t, path, strings.Replace(string(data), `"Sandbox":true`, `"Sandbox":false`, 1))
				if err := transact(root, true, next, prior); !errors.Is(err, errForeign) {
					t.Fatalf("wrong mode: %v", err)
				}
			}
			previous := filepath.Join(filepath.Dir(root.Name()), backupPrefix+"existing")
			writeTestFile(t, previous, "saved")
			for range 2 {
				if err := transact(root, sandbox, next, prior); err != nil {
					t.Fatal(err)
				}
				checkBytes(t, filepath.Join(gen, "__init__.py"), "new")
				checkBytes(t, filepath.Join(root.Name(), "app", exe), "new")
				entries, err := os.ReadDir(gen)
				if err != nil || len(entries) != 1 {
					t.Fatal("legacy code carried forward", entries, err)
				}
			}
			if err := transact(root, sandbox, nil, prior); err != nil {
				t.Fatal(err)
			}
			checkBytes(t, previous, "saved")
			for _, path := range backups(t, root, 2) {
				if path != previous {
					verifyOriginals(t, filepath.Join(path, "gen"))
				}
			}
		})
	}
}

func TestLegacyRollback(t *testing.T) {
	root, prior, next, gen := oldPreview(t)
	checkFailure := func(name string, got, want error) {
		t.Helper()
		if !errors.Is(got, want) {
			t.Fatalf("%s: %v, want %v", name, got, want)
		}
		verifyOriginals(t, gen)
		checkBytes(t, filepath.Join(root.Name(), "app", exe), "old")
		backups(t, root, 0)
	}
	checkFailure("different build", transact(root, true, next, receipt7251), errForeign)
	checkFailure("uninstall", transact(root, true, nil, prior), errForeign)
	bad := []string{next[0], "invalid", next[2]}
	checkFailure("bad archive", transact(root, true, bad, prior), errPayload)
	checkFailure("failed activation", activate(root, "missing-stage", true), os.ErrNotExist)
	if err := transact(root, true, next, prior); err != nil {
		t.Fatal("retry", err)
	}
}

func TestLegacyRefusesUnrelatedFiles(t *testing.T) {
	for _, reason := range []string{"extra", "changed module", "changed marker", "missing", "wrong name", "directory", "hard link", "untracked elsewhere", "changed program"} {
		t.Run(reason, func(t *testing.T) {
			root, prior, next, gen := oldPreview(t)
			file := filepath.Join(gen, "UIAutomationClient.py")
			marker := filepath.Join(gen, "__init__.py")
			outside := filepath.Join(filepath.Dir(root.Name()), "dictionary.txt")
			writeTestFile(t, outside, "personal")
			want := errForeign
			var err error
			switch reason {
			case "extra":
				writeTestFile(t, filepath.Join(gen, "notes.txt"), "personal")
			case "changed module":
				writeTestFile(t, file, legacyFiles()["UIAutomationClient.py"]+"# notes")
			case "changed marker":
				writeTestFile(t, marker, "personal")
			case "missing":
				err = os.Remove(file)
			case "wrong name":
				err = os.Rename(file, file+".old")
			case "directory":
				if err = os.Remove(file); err == nil {
					err = os.Mkdir(file, 0700)
				}
			case "hard link":
				err = os.Link(file, filepath.Join(filepath.Dir(root.Name()), "alias.py"))
			case "untracked elsewhere":
				writeTestFile(t, filepath.Join(root.Name(), "app", "user.txt"), "personal")
			case "changed program":
				writeTestFile(t, filepath.Join(root.Name(), "app", "voxtnew-helper.exe"), "personal")
				want = errChanged
			}
			if err != nil {
				t.Fatal(err)
			}
			if err := transact(root, true, next, prior); !errors.Is(err, want) {
				t.Fatalf("got %v, want %v", err, want)
			}
			checkBytes(t, outside, "personal")
			checkBytes(t, filepath.Join(root.Name(), "app", exe), "old")
			backups(t, root, 0)
		})
	}
}
