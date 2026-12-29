package harness

import (
	"context"
	"crypto/sha512"
	"encoding/base64"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
)

type desktopRelease struct {
	URL, SHA512 string
	Size        int64
}

// Pinned from https://download.deepseek.com/dsh-desk/feeds/mac-arm64/stable-mac.yml.
const (
	WindowsVersion      = "0.4.0-rc.2"
	WindowsDownloadSize = 313306880
	WindowsInstallSpace = 2048 << 20
	DownloadSize        = 376408088
	InstallSpace        = 1536 << 20
)

var (
	ErrUnsupported = errors.New("unsupported platform for the desktop task runtime")
	ErrInUse       = errors.New("quit DeepSeek Harness before updating")
	ErrDownload    = errors.New("DeepSeek Harness download failed")
	ErrDamaged     = errors.New("DeepSeek Harness download failed verification")
)

// Runs covers the signed releases for which Voxt has a tested plugin.
func Runs() bool {
	return runtime.GOOS == "darwin" && runtime.GOARCH == "arm64" ||
		runtime.GOOS == "windows" && runtime.GOARCH == "amd64"
}

// Install adds the official app to Applications on macOS, or a private versioned directory on Windows.
func Install(ctx context.Context, applications, previous string, progress func(done, total int64)) error {
	if runtime.GOOS == "windows" {
		return installWindows(ctx, applications, previous, progress)
	}
	if !Runs() {
		return ErrUnsupported
	}
	release := desktopRelease{
		URL:    "https://download.deepseek.com/dsh-desk/bin/mac-arm64/stable/deepseek-harness-" + DesktopVersion + "-mac-arm64.zip",
		SHA512: "p9yIGtX8RTqhu/aSatb55ZSbPhNqAr4bCnygUV6g9k7envuYIW+6Tl4peMRiC0dUBZYQ2edYFZ3WturyrBILyw==",
		Size:   DownloadSize,
	}
	dir, err := installLocation(applications, previous)
	if err != nil {
		return err
	}
	return release.install(ctx, dir, previous != "", progress)
}

func installLocation(applications, previous string) (string, error) {
	if previous != "" {
		bundle, ok := strings.CutSuffix(previous, desktopCLI)
		if !ok || filepath.Base(bundle) != desktopName {
			return "", ErrDesktopInvalid
		}
		applications = filepath.Dir(bundle)
	}
	return applications, nil
}

func (release desktopRelease) install(ctx context.Context, applications string, update bool, progress func(done, total int64)) error {
	if err := os.MkdirAll(applications, 0o755); err != nil {
		return err
	}
	dest := filepath.Join(applications, desktopName)
	var old os.FileInfo
	if update {
		if _, err := FindRuntime(applications); err != ErrDesktopOld {
			return ErrDesktopUnknown
		}
		var err error
		if old, err = os.Lstat(dest); err != nil {
			return err
		}
		if err := checkIdle(ctx, dest); err != nil {
			return err
		}
		if err := verifyBundle(ctx, dest, ""); err != nil {
			return err
		}
	} else if _, err := os.Lstat(dest); !os.IsNotExist(err) {
		if err != nil {
			return err
		}
		return os.ErrExist
	}
	staging, err := os.MkdirTemp(applications, stagePrefix+"*")
	if err != nil {
		return err
	}
	lock, err := markInstall(staging)
	if err != nil {
		return errors.Join(err, os.RemoveAll(staging))
	}
	defer lock.Close()
	defer func() {
		if err := os.RemoveAll(staging); err != nil {
			log.Printf("tasks: could not clean installer staging: %v", err)
		}
	}()
	file, err := os.Create(filepath.Join(staging, "desktop.zip"))
	if err != nil {
		return err
	}
	err = download(ctx, release, file, progress)
	closeErr := file.Close()
	if err != nil {
		return err
	}
	if closeErr != nil {
		return closeErr
	}
	// ditto preserves the signed bundle's symlinks and executable bits.
	unpack := exec.CommandContext(ctx, "/usr/bin/ditto", "-x", "-k", file.Name(), staging)
	unpack.ExtraFiles = []*os.File{lock} // Keep the lock if ditto outlives Voxt.
	if err := unpack.Run(); err != nil {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		return fmt.Errorf("%w: %v", ErrDamaged, err)
	}
	bin, err := FindRuntime(staging)
	if err != nil || VerifyDesktop(ctx, bin) != nil {
		return ErrDamaged
	}
	if update {
		now, err := os.Lstat(dest)
		if err != nil || !os.SameFile(old, now) {
			return ErrDesktopUnknown
		}
		if _, err := FindRuntime(applications); err != ErrDesktopOld {
			return ErrDesktopUnknown
		}
		if err := checkIdle(ctx, dest); err != nil {
			return err
		}
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	return publishDesktop(filepath.Join(staging, desktopName), dest, update)
}

func checkIdle(ctx context.Context, dest string) error {
	bundle, err := filepath.EvalSymlinks(dest)
	if err != nil {
		return err
	}
	running, err := exec.CommandContext(ctx, "/bin/ps", "-axww", "-o", "comm=").Output()
	if ctx.Err() != nil {
		return ctx.Err()
	}
	if err != nil || strings.Contains(string(running), bundle+"/Contents/") {
		return ErrInUse
	}
	return nil
}

func download(ctx context.Context, release desktopRelease, file *os.File, progress func(done, total int64)) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, release.URL, nil)
	if err != nil {
		return err
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		return fmt.Errorf("%w: %v", ErrDownload, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("%w: %s", ErrDownload, resp.Status)
	}
	sum := sha512.New()
	counter := &counting{total: release.Size, progress: progress}
	n, err := io.Copy(io.MultiWriter(file, sum, counter), io.LimitReader(resp.Body, release.Size+1))
	switch {
	case ctx.Err() != nil:
		return ctx.Err()
	case err != nil:
		return fmt.Errorf("%w: %v", ErrDownload, err)
	case n != release.Size || base64.StdEncoding.EncodeToString(sum.Sum(nil)) != release.SHA512:
		return ErrDamaged
	}
	return nil
}

// counting tells progress how much came.
type counting struct {
	done, total int64
	progress    func(done, total int64)
}

func (c *counting) Write(p []byte) (int, error) {
	c.done += int64(len(p))
	if c.progress != nil {
		c.progress(c.done, c.total)
	}
	return len(p), nil
}
