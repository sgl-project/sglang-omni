package harness

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"syscall"
	"unsafe"

	"golang.org/x/sys/windows"

	"github.com/sgl-project/sglang-omni/Voxt/internal/foldersnap"
)

// Authenticode protects the PE. A second, independent pin is necessary
// for the JavaScript in app.asar, unpacked native modules and adjacent DLLs.
// The manifest is derived only from the verified release, see the release
// test. Lines are SHA256 as lower-case hex, two spaces, UTF-8 relative name,
// LF, sorted by slash-separated relative name.
const windowsTree = "272c74f7d0417b3b6d06e86cd5430467659ab83a9fc156b5a50f2782896806e4"
const windowsDesktopFiles = 8034

// Never search PATH, a project, the current directory or a file association.
// A different global version is left alone. Only offer a private install.
func FindWindowsDesktop(private string) (string, error) {
	if bin, err := windowsCandidate(private); err != ErrNotInstalled {
		return bin, err
	}
	for _, folder := range []*windows.KNOWNFOLDERID{windows.FOLDERID_LocalAppData, windows.FOLDERID_ProgramFiles} {
		dir, err := windows.KnownFolderPath(folder, 0)
		if err != nil {
			continue
		}
		if folder == windows.FOLDERID_LocalAppData {
			dir = filepath.Join(dir, "Programs")
		}
		if bin, err := windowsCandidate(filepath.Join(dir, "DeepSeek Harness")); err == nil {
			return bin, nil
		}
	}
	return "", ErrNotInstalled
}

// Keep the three-second setup refresh cheap. Full validation happens
// before launch, off the UI thread, for each new or resumed session.
func windowsCandidate(dir string) (string, error) {
	if !filepath.IsAbs(dir) || len(filepath.VolumeName(dir)) != 2 || filepath.Dir(dir) == dir {
		return "", ErrDesktopInvalid
	}
	if _, err := os.Lstat(dir); errors.Is(err, fs.ErrNotExist) {
		return "", ErrNotInstalled
	}
	real, err := foldersnap.ResolvePath(dir)
	if err != nil || !strings.EqualFold(real, filepath.Clean(dir)) {
		return "", ErrDesktopInvalid
	}
	for name, size := range map[string]int64{windowsExecutable: 246534640, "resources/app.asar": 248415934} {
		fi, err := os.Lstat(filepath.Join(dir, name))
		if err != nil || !fi.Mode().IsRegular() || fi.Size() != size {
			return "", ErrDesktopInvalid
		}
	}
	return filepath.Join(dir, windowsExecutable), nil
}

func signedWindowsBinary(path string) error {
	name, err := windows.UTF16PtrFromString(path)
	if err != nil {
		return err
	}
	file := windows.WinTrustFileInfo{Size: uint32(unsafe.Sizeof(windows.WinTrustFileInfo{})), FilePath: name}
	data := windows.WinTrustData{
		Size:                            uint32(unsafe.Sizeof(windows.WinTrustData{})),
		UIChoice:                        windows.WTD_UI_NONE,
		UnionChoice:                     windows.WTD_CHOICE_FILE,
		FileOrCatalogOrBlobOrSgnrOrCert: unsafe.Pointer(&file),
		StateAction:                     windows.WTD_STATEACTION_VERIFY,
		ProvFlags:                       windows.WTD_CACHE_ONLY_URL_RETRIEVAL,
	}
	err = windows.WinVerifyTrustEx(windows.InvalidHWND, &windows.WINTRUST_ACTION_GENERIC_VERIFY_V2, &data)
	data.StateAction = windows.WTD_STATEACTION_CLOSE
	return errors.Join(err, windows.WinVerifyTrustEx(windows.InvalidHWND, &windows.WINTRUST_ACTION_GENERIC_VERIFY_V2, &data))
}

func windowsManifest(ctx context.Context, dir string) (string, error) {
	var paths []string
	var total int64
	err := filepath.WalkDir(dir, func(path string, e fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		fi, err := e.Info()
		if err != nil {
			return err
		}
		attr, ok := fi.Sys().(*syscall.Win32FileAttributeData)
		if !ok || attr.FileAttributes&windows.FILE_ATTRIBUTE_REPARSE_POINT != 0 {
			return ErrDesktopInvalid
		}
		if fi.IsDir() {
			return nil
		}
		if !fi.Mode().IsRegular() {
			return ErrDesktopInvalid
		}
		rel, err := filepath.Rel(dir, path)
		if err != nil || !filepath.IsLocal(rel) {
			return ErrDesktopInvalid
		}
		// NSIS adds its uninstaller only to a system installation.
		if rel == "Uninstall DeepSeek Harness.exe" {
			return nil
		}
		total += fi.Size()
		if len(paths) >= windowsDesktopFiles || total > 2<<30 {
			return ErrDesktopInvalid
		}
		paths = append(paths, filepath.ToSlash(rel))
		return nil
	})
	if err != nil {
		return "", err
	}
	if len(paths) != windowsDesktopFiles {
		return "", ErrDesktopInvalid
	}
	slices.Sort(paths)
	root, err := os.OpenRoot(dir)
	if err != nil {
		return "", err
	}
	defer root.Close()
	tree := sha256.New()
	buf := make([]byte, 256<<10)
	for _, path := range paths {
		if err := ctx.Err(); err != nil {
			return "", err
		}
		f, err := root.Open(path)
		if err != nil {
			return "", err
		}
		sum := sha256.New()
		_, err = io.CopyBuffer(sum, struct{ io.Reader }{f}, buf)
		if err = errors.Join(err, f.Close()); err != nil {
			return "", err
		}
		fmt.Fprintf(tree, "%x  %s\n", sum.Sum(nil), path)
	}
	return fmt.Sprintf("%x", tree.Sum(nil)), nil
}

func verifyWindowsDesktop(ctx context.Context, bin string) error {
	dir := filepath.Dir(bin)
	exe, err := windowsCandidate(dir)
	if err != nil || bin != exe || signedWindowsBinary(bin) != nil {
		return ErrDesktopInvalid
	}
	got, err := windowsManifest(ctx, dir)
	if ctx.Err() != nil {
		return ctx.Err()
	}
	if err != nil || got != windowsTree {
		return ErrDesktopInvalid
	}
	return nil
}
