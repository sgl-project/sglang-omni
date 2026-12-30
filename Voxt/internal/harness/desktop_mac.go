//go:build !windows

package harness

import (
	"context"
	"io/fs"
	"os/exec"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/appbundle"
)

const (
	desktopName      = "DeepSeek Harness.app"
	desktopExe       = "/Contents/MacOS/DeepSeek Harness"
	desktopResources = "/Contents/Resources"
	desktopCLIPath   = "/runtime/cli/bin/dsh"
	desktopHostPath  = "/app.asar/dsh/node_modules/@deepseek-ai/dsh-desktop-host/lib/cli.js"
	desktopUnpacked  = desktopResources + "/app.asar.unpacked/dsh/node_modules/@deepseek-ai"
)

func runnable(st fs.FileInfo) bool { return st.Mode()&0o111 != 0 }

func installedVersion(bundle string) (string, error) {
	return appbundle.Version(bundle + desktopResources)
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
