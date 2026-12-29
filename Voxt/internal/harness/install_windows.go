package harness

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"

	"golang.org/x/sys/windows"

	"github.com/sgl-project/sglang-omni/Voxt/internal/privatefile"
)

// The Windows desktop release stores a standard, self-contained 7-Zip
// archive. Use the exact range of the pinned installer, never run NSIS,
// register a second app, update the user's copy or accept a different feed.
// Source: https://download.deepseek.com/dsh-desk/feeds/win-x64/stable.yml
const (
	windowsArchiveOffset = 889370
	windowsArchiveSize   = 312092345
	windowsArchiveSHA    = "581dfe328c191bf693b63b556a57649504f11d622834e90cb34b0ee19e35ffa1"
)

var windowsRelease = desktopRelease{
	URL:    "https://download.deepseek.com/dsh-desk/bin/win-x64/stable/deepseek-harness-" + WindowsVersion + "-win-x64.exe",
	SHA512: "UrTaI7TfAHenK88covf2IoxVvFjFnkfbeoSuFQjeGm+0EDhT75WalmYPaPDjt78afMMyEG87qJ/MZHF+5zbRVA==",
	Size:   WindowsDownloadSize,
}

func installWindows(ctx context.Context, dir, previous string, progress func(int64, int64)) error {
	if runtime.GOARCH != "amd64" || previous != "" {
		return ErrUnsupported
	}
	return stageWindows(ctx, dir, func(file *os.File) error {
		return download(ctx, windowsRelease, file, progress)
	})
}

func stageWindows(ctx context.Context, dir string, fetch func(*os.File) error) error {
	if _, err := windowsCandidate(dir); err != ErrNotInstalled {
		return errors.Join(os.ErrExist, err)
	}
	parent := filepath.Dir(dir)
	if err := privatefile.EnsureDir(parent); err != nil {
		return err
	}
	stage, err := privatefile.TempDir(parent, stagePrefix)
	if err != nil {
		return err
	}
	defer os.RemoveAll(stage)
	setup := filepath.Join(stage, "desktop.exe")
	f, err := os.OpenFile(setup, os.O_RDWR|os.O_CREATE|os.O_EXCL, 0600)
	if err != nil {
		return err
	}
	if err = errors.Join(fetch(f), f.Close()); err != nil {
		return err
	}
	if ctx.Err() != nil {
		return ctx.Err()
	}
	if signedWindowsBinary(setup) != nil {
		return ErrDamaged
	}
	archive := filepath.Join(stage, "app.7z")
	if err := copyWindowsArchive(setup, archive); err != nil {
		return err
	}
	if err := os.Remove(setup); err != nil {
		return err
	}
	// Use the OS tar/libarchive at its absolute system path. A project may
	// have a different tar.exe. No files are extracted into the workspace.
	system, err := windows.GetSystemDirectory()
	if err != nil {
		return err
	}
	app := filepath.Join(stage, "app")
	if err := privatefile.EnsureDir(app); err != nil {
		return err
	}
	cmd := exec.CommandContext(ctx, filepath.Join(system, "tar.exe"), "-xf", archive, "-C", app, "--no-same-owner", "--no-same-permissions")
	cmd.Dir = stage
	cmd.SysProcAttr = newSession()
	cmd.Env = windowsEnvironment(Config{Home: stage, Bare: true})
	if err := cmd.Run(); err != nil {
		return fmt.Errorf("extract the verified 7-Zip payload with Windows tar: %w", err)
	}
	if err := verifyWindowsDesktop(ctx, filepath.Join(app, windowsExecutable)); err != nil {
		return err
	}
	if ctx.Err() != nil {
		return ctx.Err()
	}
	from, err := windows.UTF16PtrFromString(app)
	if err != nil {
		return err
	}
	to, err := windows.UTF16PtrFromString(dir)
	if err != nil {
		return err
	}
	// Unlike os.Rename, no MOVEFILE_REPLACE_EXISTING.
	return windows.MoveFileEx(from, to, 0)
}

func copyWindowsArchive(setup, archive string) error {
	src, err := os.Open(setup)
	if err != nil {
		return err
	}
	defer src.Close()
	dst, err := os.OpenFile(archive, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	if err != nil {
		return err
	}
	sum := sha256.New()
	n, err := io.Copy(io.MultiWriter(dst, sum), io.NewSectionReader(src, windowsArchiveOffset, windowsArchiveSize))
	if err = errors.Join(err, dst.Close()); err != nil {
		return err
	}
	if n != windowsArchiveSize || fmt.Sprintf("%x", sum.Sum(nil)) != windowsArchiveSHA {
		return ErrDamaged
	}
	return nil
}
