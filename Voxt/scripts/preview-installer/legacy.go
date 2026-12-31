package main

import (
	"bytes"
	"crypto/rand"
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"strings"
)

const (
	// SHA-256 of the complete sandbox receipt from the published x64
	// 2.2.1-preview.725.1 installer, including its 6,804 file digests.
	receipt7251  = "8bf5b95ccac55280c3fe03ebda2b3525dd8249a9cfe0a123e2bb566ec6771ac4"
	generatedDir = "sglive/Lib/site-packages/comtypes/gen"
	oleModule    = "_00020430_0000_0000_C000_000000000046_0_2_0"
	uiaModule    = "_944DE083_8FB8_45CF_BCB7_C477ACB2F897_0_1_0"
	backupPrefix = "Voxt Preview 725.1 backup-"
)

// The caller already checked the mode against the requested install path.
// Sandbox is the only field that differs in a per-user install.
func matchesReceipt(data []byte, expected string) bool {
	normalized := bytes.Replace(data, []byte(`"Sandbox":false`), []byte(`"Sandbox":true`), 1)
	return fmt.Sprintf("%x", sha256.Sum256(normalized)) == expected
}

// comtypes 1.5.1 varies symbol order and system typelib timestamps. Use the
// generator's framing to recognize the cache. Never run or discard its code.
var versionLine = regexp.MustCompile(`\n_check_version\('1\.5\.1', [0-9]+\.[0-9]{6}\)\n\n$`)

func generatedModule(name string, data []byte) bool {
	text := strings.ReplaceAll(string(data), "\r\n", "\n")
	if strings.IndexByte(text, 0) >= 0 {
		return false
	}
	friendly := func(module string) bool {
		return strings.HasPrefix(text, "from enum import IntFlag\n\nimport comtypes.gen."+module+" as __wrapper_module__\nfrom comtypes.gen."+module+" import (\n") &&
			strings.Contains(text, "\n__all__ = [\n") && strings.HasSuffix(text, "\n]\n\n")
	}
	wrapper := func(library string) bool {
		return strings.HasPrefix(text, "# -*- coding: mbcs -*-\n\nfrom ctypes import *\n") &&
			strings.Contains(text, "\ntypelib_path = '") && strings.Contains(text, library+"'\n") &&
			strings.Contains(text, "\n__all__ = [\n") && versionLine.MatchString(text)
	}
	switch name {
	case "__init__.py":
		return text == "# comtypes.gen package, directory for generated files.\n"
	case "stdole.py":
		return friendly(oleModule) && strings.Contains(text, "'IFont'")
	case "UIAutomationClient.py":
		return friendly(uiaModule) && strings.Contains(text, "'IUIAutomation'")
	case oleModule + ".py":
		return wrapper("stdole2.tlb") && strings.Contains(text, "'IFont'")
	case uiaModule + ".py":
		return wrapper("UIAutomationCore.dll") && strings.Contains(text, "'IUIAutomation'")
	}
	return false
}

func checkGenerated(root *os.Root, name string) error {
	info, err := root.Lstat(name)
	if err != nil || !info.IsDir() || redirected(info) {
		return errForeign
	}
	dir, err := root.OpenRoot(name)
	if err != nil {
		return err
	}
	defer dir.Close()
	files, err := fs.ReadDir(dir.FS(), ".")
	if err != nil || len(files) != 5 {
		return errForeign
	}
	const maxSize = 1 << 20
	for _, entry := range files {
		info, err := entry.Info()
		if err != nil || !info.Mode().IsRegular() || redirected(info) || info.Size() > maxSize {
			return errForeign
		}
		if busy(filepath.Join(dir.Name(), entry.Name())) {
			return errBusy
		}
		f, err := dir.Open(entry.Name())
		if err != nil {
			return err
		}
		single := singleLink(f)
		data, err := io.ReadAll(io.LimitReader(f, maxSize+1))
		f.Close()
		if !single || err != nil || len(data) > maxSize || !generatedModule(entry.Name(), data) {
			return errForeign
		}
	}
	return nil
}

// Move the entire directory into a fresh sibling, outside both the payload
// and its uninstaller. If activation fails, put it back before the caller
// restores .previous. Only an empty backup container can ever be removed.
func activateWithBackup(root *os.Root, stage string) (err error) {
	parent, err := os.OpenRoot(filepath.Dir(root.Name()))
	if err != nil {
		return err
	}
	defer parent.Close()
	base := filepath.Base(root.Name())
	here, err := root.Stat(".")
	if err != nil {
		return err
	}
	there, err := parent.Lstat(base)
	if err != nil || redirected(there) || !os.SameFile(here, there) {
		return errPath
	}
	container := backupPrefix + rand.Text()
	if err = parent.Mkdir(container, 0700); err != nil {
		return err
	}
	from := filepath.Join(base, ".previous", filepath.FromSlash(generatedDir))
	to := filepath.Join(container, "gen")
	if err = parent.Rename(from, to); err != nil {
		return errors.Join(errBusy, err, parent.Remove(container))
	}
	if err = checkGenerated(parent, to); err == nil {
		err = root.Rename(stage, "app")
	}
	if err != nil {
		if restore := parent.Rename(to, from); restore != nil {
			return errors.Join(err, restore)
		}
		return errors.Join(err, parent.Remove(container))
	}
	return nil
}
