package harness

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"

	"golang.org/x/mod/semver"
)

// The installer pins a release. An existing signed app may be newer.
const (
	DesktopVersion        = "0.4.0-rc.1"
	minimumDesktopVersion = "0.3.0-rc.5"
)

// Where the CLI, the Electron program and the host script are in an
// installation (desktop_mac.go, desktop_windows.go).
const (
	desktopCLI  = desktopResources + desktopCLIPath
	desktopHost = desktopResources + desktopHostPath
)

var (
	ErrNotInstalled   = errors.New("install DeepSeek Harness " + DesktopVersion + " in Applications")
	ErrDesktopOld     = errors.New("update DeepSeek Harness to " + DesktopVersion)
	ErrDesktopUnknown = errors.New("unrecognized DeepSeek Harness version")
	ErrDesktopInvalid = errors.New("could not verify DeepSeek Harness")
)

// FindRuntime only considers application folders, never the shell's PATH.
func FindRuntime(roots ...string) (string, error) {
	var candidate string
	problem := ErrNotInstalled
	for _, root := range roots {
		bin, err := desktopAt(root)
		if err == nil {
			return bin, nil
		}
		if problem == ErrNotInstalled {
			candidate, problem = bin, err
		}
	}
	return candidate, problem
}

func desktopAt(root string) (string, error) {
	bundle := filepath.Join(root, desktopName)
	st, err := os.Lstat(bundle)
	if os.IsNotExist(err) {
		return "", ErrNotInstalled
	}
	if err != nil || !st.IsDir() {
		return "", ErrDesktopInvalid
	}
	if _, err := desktopVersion(bundle); err != nil {
		if err == ErrDesktopOld {
			return bundle + desktopCLI, err
		}
		return "", err
	}
	bin := bundle + desktopCLI
	if st, err := os.Lstat(bin); err != nil || !st.Mode().IsRegular() || !runnable(st) {
		return "", ErrDesktopInvalid
	}
	return bin, nil
}

func desktopVersion(bundle string) (string, error) {
	version, err := installedVersion(bundle)
	if err != nil {
		return "", ErrDesktopInvalid
	}
	v := "v" + version
	if !semver.IsValid(v) || !strings.HasPrefix(v, semver.MajorMinor(v)+".") {
		return "", ErrDesktopUnknown
	}
	if semver.Compare(v, "v"+minimumDesktopVersion) < 0 {
		return "", ErrDesktopOld
	}
	return version, nil
}

// VerifyDesktop runs before each launch. Polling the UI only reads the version.
func VerifyDesktop(ctx context.Context, bin string) error {
	bundle, ok := strings.CutSuffix(bin, desktopCLI)
	if !ok {
		return ErrDesktopInvalid
	}
	version, err := desktopVersion(bundle)
	if err != nil {
		return err
	}
	return verifyBundle(ctx, bundle, version)
}

// desktopInvocation mirrors the pinned launcher's final exec: the macOS
// shell script, or dsh.cmd on Windows. On a Mac executing the script inside
// the bundle can cause an App Management prompt even for a status query; on
// Windows cmd.exe would read the arguments again. Keep the original CLI path for discovery and signature
// checks. Never resolve a runtime from PATH or change a sandbox wrapper.
func desktopInvocation(command []string) ([]string, bool) {
	if len(command) != 1 {
		return command, false
	}
	bundle, ok := strings.CutSuffix(command[0], desktopCLI)
	if !ok || !filepath.IsAbs(bundle) {
		return command, false
	}
	return []string{bundle + desktopExe, "--expose-internals", bundle + desktopHost}, true
}
