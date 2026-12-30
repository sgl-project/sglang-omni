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
	"path/filepath"
	"runtime"
	"strings"
)

type desktopRelease struct {
	URL, SHA512 string
	Size        int64
}

// InstallSpace is the free disk an installation needs.
const InstallSpace = 1536 << 20

var (
	ErrUnsupported = errors.New("this installer requires a Mac with Apple silicon or a 64-bit Intel or AMD Windows PC")
	ErrInUse       = errors.New("quit DeepSeek Harness before updating")
	ErrDownload    = errors.New("DeepSeek Harness download failed")
	ErrDamaged     = errors.New("DeepSeek Harness download failed verification")
)

// Runs reports whether DeepSeek Harness runs on this computer: its
// desktop app is built for Macs with Apple silicon and for 64-bit Windows
// on Intel and AMD processors.
func Runs() bool {
	return runtime.GOOS == "darwin" && runtime.GOARCH == "arm64" || runtime.GOOS == "windows" && runtime.GOARCH == "amd64"
}

// Install adds the official app to the user's Applications folder, or
// to their Programs folder on Windows.
func Install(ctx context.Context, applications, previous string, progress func(done, total int64)) error {
	if !Runs() {
		return ErrUnsupported
	}
	dir, err := installLocation(applications, previous)
	if err != nil {
		return err
	}
	return pinnedRelease.install(ctx, dir, previous != "", progress)
}

// install puts the release in dir: it never replaces an app it does not
// know, nor one that runs (checkIdle), and places the verified download
// the platform's way (placeDesktop).
func (release desktopRelease) install(ctx context.Context, dir string, update bool, progress func(done, total int64)) error {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	dest := filepath.Join(dir, desktopName)
	var old os.FileInfo
	if update {
		if _, err := FindRuntime(dir); err != ErrDesktopOld {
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
	staging, err := os.MkdirTemp(dir, stagePrefix+"*")
	if err != nil {
		return err
	}
	lock, err := markInstall(staging)
	if err != nil {
		return errors.Join(err, os.RemoveAll(staging))
	}
	defer lock.Close()
	defer func() {
		unlockToRemove(lock) // Windows removes no open file
		if err := os.RemoveAll(staging); err != nil {
			log.Printf("tasks: could not clean installer staging: %v", err)
		}
	}()
	file, err := os.Create(filepath.Join(staging, downloadName))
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
	return placeDesktop(ctx, placement{dir: dir, dest: dest, staging: staging, download: file.Name(), lock: lock, old: old})
}

// placement is a verified download on its way to dest. old is dest as the
// update found it, nil for a new installation.
type placement struct {
	dir, dest, staging, download string
	lock                         *os.File
	old                          os.FileInfo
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
