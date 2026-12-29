package harness

import (
	"context"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"time"

	"golang.org/x/mod/semver"

	"github.com/sgl-project/sglang-omni/Voxt/internal/appbundle"
)

// The installer pins a release. An existing signed app may be newer.
const (
	DesktopVersion        = "0.4.0-rc.1"
	minimumDesktopVersion = "0.3.0-rc.5"
	desktopName           = "DeepSeek Harness.app"
	desktopCLI            = "/Contents/Resources/runtime/cli/bin/dsh"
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
	if st, err := os.Lstat(bin); err != nil || !st.Mode().IsRegular() || runtime.GOOS != "windows" && st.Mode()&0o111 == 0 {
		return "", ErrDesktopInvalid
	}
	return bin, nil
}

func desktopVersion(bundle string) (string, error) {
	version, err := appbundle.Version(filepath.Join(bundle, "Contents", "Resources"))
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
	if runtime.GOOS == "windows" {
		return verifyWindowsDesktop(ctx, bin)
	}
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

func verifyBundle(ctx context.Context, bundle, version string) error {
	const identity = `anchor apple generic and identifier "com.deepseek.dsh" and certificate leaf[subject.OU] = "NAN929V4UM"`
	requirement := identity
	if version != "" {
		requirement += ` and info[CFBundleShortVersionString] = "` + version + `"`
	}
	ctx, cancel := context.WithTimeout(ctx, 15*time.Second)
	defer cancel()
	if exec.CommandContext(ctx, "/usr/bin/codesign", "--verify", "--strict", "-R="+requirement, bundle).Run() != nil {
		return ErrDesktopInvalid
	}
	return nil
}

const windowsExecutable = "DeepSeek Harness.exe"

func windowsDesktop(command []string) bool {
	return runtime.GOOS == "windows" && len(command) == 1 && filepath.IsAbs(command[0]) && filepath.Base(command[0]) == windowsExecutable
}

// desktopInvocation mirrors the pinned macOS launcher's final exec. Executing
// the shell script inside the bundle can cause an App Management prompt even
// for a status query. Keep the original CLI path for discovery and signature
// checks. Never resolve a runtime from PATH or change a sandbox wrapper.
func desktopInvocation(command []string) ([]string, bool) {
	if len(command) != 1 {
		return command, false
	}
	if windowsDesktop(command) {
		return []string{command[0], "--expose-internals", filepath.Join(filepath.Dir(command[0]), "resources", "app.asar", "dsh", "node_modules", "@deepseek-ai", "dsh-desktop-host", "lib", "cli.js")}, true
	}
	bundle, ok := strings.CutSuffix(command[0], desktopCLI)
	if !ok || !filepath.IsAbs(bundle) {
		return command, false
	}
	return []string{
		bundle + "/Contents/MacOS/DeepSeek Harness",
		"--expose-internals",
		bundle + "/Contents/Resources/app.asar/dsh/node_modules/@deepseek-ai/dsh-desktop-host/lib/cli.js",
	}, true
}
