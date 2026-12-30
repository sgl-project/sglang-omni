package harness

import (
	"os"
	"path/filepath"
	"testing"
)

var testBundles = []string{`C:\Users\test\AppData\Local\Programs\DeepSeek Harness`, `C:\Users\test\AppData\Roaming\Voxt\desktop\0.3.0-rc.2\DeepSeek Harness`}

// writeTestDesktop makes an installation of version that is not signed.
// A test cannot write a version resource, so the version is in a file
// beside the program while the test runs.
func writeTestDesktop(t *testing.T, root, version string) string {
	t.Helper()
	bundle := filepath.Join(root, desktopName)
	bin := bundle + desktopCLI
	if err := os.MkdirAll(filepath.Dir(bin), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(bundle+desktopExe+".version", []byte(version), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(bin, nil, 0o755); err != nil {
		t.Fatal(err)
	}
	if !FakeVersions {
		FakeVersions = true
		t.Cleanup(func() { FakeVersions = false })
	}
	return bin
}
