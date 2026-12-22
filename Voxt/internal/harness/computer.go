package harness

import (
	"context"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
)

// The running helper can be a versioned copy outside the installation.
type ComputerAccess struct {
	Path            string
	Accessibility   bool
	ScreenRecording bool
}

const accessProbe = `import {writeFileSync} from 'node:fs';
export const name='voxt-access-check';
export const inject=['cuaAccess'];
export async function apply(ctx) {
 const {accessibility,screenRecording,launchApplication}=await ctx.cuaAccess.systemStatus();
 writeFileSync(new URL('status.json',import.meta.url),JSON.stringify({path:launchApplication?.path,accessibility,screenRecording}),{flag:'wx',mode:0o600});
}`

// ComputerHelper checks the native session owner without opening any user app.
func ComputerHelper(ctx context.Context, bin string) (ComputerAccess, error) {
	var status ComputerAccess
	if err := VerifyDesktop(ctx, bin); err != nil {
		return status, err
	}
	dir, err := os.MkdirTemp("/tmp", "voxt-check-")
	if err != nil {
		return status, err
	}
	defer os.RemoveAll(dir)
	plugin, patch := filepath.Join(dir, "check.mjs"), filepath.Join(dir, "check.yml")
	if err := os.WriteFile(plugin, []byte(accessProbe), 0600); err != nil {
		return status, err
	}
	if err := os.WriteFile(patch, []byte("- insert:\n    - id: voxt-access-check\n      name: "+plugin+"\n"), 0600); err != nil {
		return status, err
	}
	command, ok := desktopInvocation([]string{bin})
	if !ok {
		return status, ErrDesktopInvalid
	}
	cmd := exec.CommandContext(ctx, command[0], append(command[1:], "--profile", "cua-mcp", "--patch", patch)...)
	cmd.Dir = dir
	cmd.Env = []string{"ELECTRON_RUN_AS_NODE=1", "PATH=/usr/bin:/bin:/usr/sbin:/sbin", "HOME=" + dir, "DSH_HOME=" + filepath.Join(dir, "home"), "TMPDIR=" + dir, "DSH_CUA_CONSENT=elicit", "DSH_PERMISSION_MODE=workspace-write"}
	if err := cmd.Run(); err != nil {
		return status, err
	}
	data, err := os.ReadFile(filepath.Join(dir, "status.json"))
	if err != nil {
		return status, err
	}
	if json.Unmarshal(data, &status) != nil || !filepath.IsAbs(status.Path) || filepath.Base(status.Path) != "DSH Computer Use.app" {
		return ComputerAccess{}, ErrDesktopInvalid
	}
	const requirement = `anchor apple generic and identifier "com.deepseek.harness.computer-use" and certificate leaf[subject.OU] = "NAN929V4UM"`
	if exec.CommandContext(ctx, "/usr/bin/codesign", "--verify", "--strict", "-R="+requirement, status.Path).Run() != nil {
		return ComputerAccess{}, ErrDesktopInvalid
	}
	return status, nil
}
