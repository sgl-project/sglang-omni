package harness

import (
	"context"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/appbundle"
)

// The plugin calls private dsh APIs. Test each release before accepting it.
const (
	DesktopVersion = "0.3.0-rc.5"
	desktopName    = "DeepSeek Harness.app"
	desktopCLI     = "/Contents/Resources/runtime/cli/bin/dsh"
)

var (
	ErrNotInstalled   = errors.New("install DeepSeek Harness " + DesktopVersion + " in Applications")
	ErrDesktopOld     = errors.New("update DeepSeek Harness to " + DesktopVersion)
	ErrDesktopUnknown = errors.New("unsupported DeepSeek Harness version, expected " + DesktopVersion)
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
	version, err := appbundle.Version(filepath.Join(bundle, "Contents", "Resources"))
	switch {
	case err != nil:
		return "", ErrDesktopInvalid
	case strings.HasPrefix(version, "0.1."), strings.HasPrefix(version, "0.2."),
		strings.HasPrefix(version, "0.3.0-alpha."), strings.HasPrefix(version, "0.3.0-beta."),
		version == "0.3.0-rc.1", version == "0.3.0-rc.2", version == "0.3.0-rc.3", version == "0.3.0-rc.4":
		return bundle + desktopCLI, ErrDesktopOld
	case version != DesktopVersion:
		return "", ErrDesktopUnknown
	}
	bin := bundle + desktopCLI
	if st, err := os.Lstat(bin); err != nil || !st.Mode().IsRegular() || st.Mode()&0o111 == 0 {
		return "", ErrDesktopInvalid
	}
	return bin, nil
}

// VerifyDesktop runs before each launch. Polling the UI only reads the version.
func VerifyDesktop(ctx context.Context, bin string) error {
	bundle, ok := strings.CutSuffix(bin, desktopCLI)
	if !ok {
		return ErrDesktopInvalid
	}
	return verifyBundle(ctx, bundle, DesktopVersion)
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

// desktopInvocation mirrors the pinned macOS launcher's final exec. Executing
// the shell script inside the bundle can cause an App Management prompt even
// for a status query. Keep the original CLI path for discovery and signature
// checks. Never resolve a runtime from PATH or change a sandbox wrapper.
func desktopInvocation(command []string) ([]string, bool) {
	if len(command) != 1 {
		return command, false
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
