//go:build !windows

package harness

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
)

// Pinned from https://download.deepseek.com/dsh-desk/feeds/mac-arm64/stable-mac.yml.
const DownloadSize = 376408088

var pinnedRelease = desktopRelease{
	URL:    "https://download.deepseek.com/dsh-desk/bin/mac-arm64/stable/deepseek-harness-" + DesktopVersion + "-mac-arm64.zip",
	SHA512: "p9yIGtX8RTqhu/aSatb55ZSbPhNqAr4bCnygUV6g9k7envuYIW+6Tl4peMRiC0dUBZYQ2edYFZ3WturyrBILyw==",
	Size:   DownloadSize,
}

// downloadName is the archive in staging.
const downloadName = "desktop.zip"

// placeDesktop unpacks the archive and moves the bundle into place.
func placeDesktop(ctx context.Context, p placement) error {
	// ditto preserves the signed bundle's symlinks and executable bits.
	unpack := exec.CommandContext(ctx, "/usr/bin/ditto", "-x", "-k", p.download, p.staging)
	unpack.ExtraFiles = []*os.File{p.lock} // Keep the lock if ditto outlives Voxt.
	if err := unpack.Run(); err != nil {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		return fmt.Errorf("%w: %v", ErrDamaged, err)
	}
	bin, err := FindRuntime(p.staging)
	if err != nil || VerifyDesktop(ctx, bin) != nil {
		return ErrDamaged
	}
	update := p.old != nil
	if update {
		now, err := os.Lstat(p.dest)
		if err != nil || !os.SameFile(p.old, now) {
			return ErrDesktopUnknown
		}
		if _, err := FindRuntime(p.dir); err != ErrDesktopOld {
			return ErrDesktopUnknown
		}
		if err := checkIdle(ctx, p.dest); err != nil {
			return err
		}
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	return publishDesktop(filepath.Join(p.staging, desktopName), p.dest, update)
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
