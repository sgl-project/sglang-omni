package harnesstest

import (
	"path/filepath"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
)

// layout is the installation's dsh.cmd, and the file beside its program
// that says its version while the test runs (harness.FakeVersions).
func layout(t testing.TB, root, version string) (bin, info, data string) {
	if !harness.FakeVersions {
		harness.FakeVersions = true
		t.Cleanup(func() { harness.FakeVersions = false })
	}
	bundle := filepath.Join(root, "DeepSeek Harness")
	return filepath.Join(bundle, "resources", "runtime", "cli", "bin", "dsh.cmd"),
		filepath.Join(bundle, "DeepSeek Harness.exe.version"), version
}
