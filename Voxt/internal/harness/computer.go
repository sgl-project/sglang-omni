package harness

import (
	"context"
	"encoding/hex"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
)

// The running helper can be a versioned copy outside the installation.
type ComputerAccess struct {
	Path            string
	Accessibility   bool
	ScreenRecording bool
}

const computerBundle = "DSH Computer Use.app"

func verifyComputer(ctx context.Context, path string) error {
	const requirement = `anchor apple generic and identifier "com.deepseek.harness.computer-use" and certificate leaf[subject.OU] = "NAN929V4UM"`
	if !filepath.IsAbs(path) || filepath.Base(path) != computerBundle || exec.CommandContext(ctx, "/usr/bin/codesign", "--verify", "--strict", "-R="+requirement, path).Run() != nil {
		return ErrDesktopInvalid
	}
	return nil
}

// Use the architecture and immutable generation selected by the signed
// desktop release, not a different copy from a previous installation.
func computerBundlePath(root string, receipt []byte) (string, error) {
	var generation struct{ Bundle string }
	if json.Unmarshal(receipt, &generation) != nil || len(generation.Bundle) != 64 {
		return "", ErrDesktopInvalid
	}
	if _, err := hex.DecodeString(generation.Bundle); err != nil {
		return "", ErrDesktopInvalid
	}
	return filepath.Join(root, generation.Bundle, computerBundle), nil
}

// ComputerHelper uses the native host's status-only request. Starting
// Electron just to display the permission dot can trigger macOS App Management.
func ComputerHelper(ctx context.Context, bin string) (ComputerAccess, error) {
	if err := VerifyDesktop(ctx, bin); err != nil {
		return ComputerAccess{}, err
	}
	arch := runtime.GOARCH
	if arch == "amd64" {
		arch = "x64"
	}
	root := filepath.Join(strings.TrimSuffix(bin, desktopCLI), "Contents/Resources/app.asar.unpacked/dsh/node_modules/@deepseek-ai/dsh-cua-macos/native/bin", "darwin-"+arch)
	data, err := os.ReadFile(filepath.Join(root, "current.json"))
	if err != nil {
		return ComputerAccess{}, err
	}
	bundle, err := computerBundlePath(root, data)
	if err != nil {
		return ComputerAccess{}, err
	}
	if err := verifyComputer(ctx, bundle); err != nil {
		return ComputerAccess{}, err
	}
	cmd := exec.CommandContext(ctx, filepath.Join(bundle, "Contents/MacOS/dsh-cua-native"))
	cmd.Dir = "/"
	cmd.Env = []string{"PATH=/usr/bin:/bin:/usr/sbin:/sbin"}
	cmd.Stdin = strings.NewReader(`{"id":"voxt","method":"permissionStatus","params":{}}` + "\n")
	output, err := cmd.Output()
	if err != nil {
		return ComputerAccess{}, err
	}
	status, err := computerStatus(output)
	if err != nil {
		return ComputerAccess{}, err
	}
	if err := verifyComputer(ctx, status.Path); err != nil {
		return ComputerAccess{}, err
	}
	return status, nil
}

func computerStatus(data []byte) (ComputerAccess, error) {
	var response struct {
		ID     string
		Result struct {
			Accessibility, ScreenRecording *bool
			LaunchApplication              struct{ Path string }
		}
	}
	if json.Unmarshal(data, &response) != nil || response.ID != "voxt" || response.Result.Accessibility == nil || response.Result.ScreenRecording == nil {
		return ComputerAccess{}, ErrDesktopInvalid
	}
	r := response.Result
	return ComputerAccess{Path: r.LaunchApplication.Path, Accessibility: *r.Accessibility, ScreenRecording: *r.ScreenRecording}, nil
}
