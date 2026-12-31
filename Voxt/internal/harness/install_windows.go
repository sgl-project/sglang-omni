package harness

import (
	"context"
	"fmt"
	"os/exec"
	"strings"
	"syscall"

	"golang.org/x/sys/windows"

	"github.com/sgl-project/sglang-omni/Voxt/internal/foldersnap"
)

// Pinned from https://download.deepseek.com/dsh-desk/feeds/win-x64/stable.yml
// at the release the Mac pins.
const DownloadSize = 313304568

var pinnedRelease = desktopRelease{
	URL:    "https://download.deepseek.com/dsh-desk/bin/win-x64/stable/deepseek-harness-" + DesktopVersion + "-win-x64.exe",
	SHA512: "eswAw7EoxHDXS002MVh/NzZAjfIYPGiaDCxJ3ElzQepsGsalbQHPbVnB/dsrl9Q9tGTtXZGaHKFR2yR52FpKVQ==",
	Size:   DownloadSize,
}

// downloadName is the installer in staging.
const downloadName = "desktop.exe"

// placeDesktop runs DeepSeek's own signed installer, for this user, into
// the user's Programs folder.
func placeDesktop(ctx context.Context, p placement) error {
	if err := verifySigned(p.download); err != nil {
		return ErrDamaged
	}
	if p.old != nil {
		if err := checkIdle(ctx, p.dest); err != nil {
			return err
		}
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if err := runInstaller(ctx, p.download, p.dest); err != nil {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		return fmt.Errorf("%w: %v", ErrDamaged, err)
	}
	bin, err := FindRuntime(p.dir)
	if err != nil || VerifyDesktop(ctx, bin) != nil {
		return ErrDamaged
	}
	return nil
}

// runInstaller installs silently for this user into dest. The installer
// reads /D= as the rest of its command line, unquoted.
func runInstaller(ctx context.Context, installer, dest string) error {
	cmd := exec.CommandContext(ctx, installer)
	cmd.SysProcAttr = &syscall.SysProcAttr{
		CmdLine:       syscall.EscapeArg(installer) + " /S /currentuser /D=" + dest,
		CreationFlags: windows.CREATE_NO_WINDOW,
		HideWindow:    true,
	}
	return cmd.Run()
}

// checkIdle refuses an update while a program of the installation runs:
// the app, its CLI, or one of their helpers.
func checkIdle(_ context.Context, dest string) error {
	bundle, err := foldersnap.RealPath(dest)
	if err != nil {
		return err
	}
	table, err := processParents()
	if err != nil {
		return ErrInUse
	}
	prefix := strings.ToLower(bundle) + `\`
	buf := make([]uint16, windows.MAX_LONG_PATH)
	for pid := range table {
		path, err := processPath(pid, buf)
		if err == nil && strings.HasPrefix(strings.ToLower(path), prefix) {
			return ErrInUse
		}
	}
	return nil
}

// processPath is pid's program, read into buf.
func processPath(pid int, buf []uint16) (string, error) {
	h, err := windows.OpenProcess(windows.PROCESS_QUERY_LIMITED_INFORMATION, false, uint32(pid))
	if err != nil {
		return "", err
	}
	defer windows.CloseHandle(h)
	n := uint32(len(buf))
	if err := windows.QueryFullProcessImageName(h, 0, &buf[0], &n); err != nil {
		return "", err
	}
	return windows.UTF16ToString(buf[:n]), nil
}
