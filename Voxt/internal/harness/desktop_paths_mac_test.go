//go:build !windows

package harness

import (
	"os"
	"path/filepath"
	"testing"
)

// Installations as the tests see them.
var testBundles = []string{"/Applications/DeepSeek Harness.app", "/Users/test/Library/Application Support/Voxt/desktop/0.3.0-rc.2/DeepSeek Harness.app"}

// writeTestDesktop makes an installation of version that is not signed.
func writeTestDesktop(t *testing.T, root, version string) string {
	t.Helper()
	bundle := filepath.Join(root, desktopName)
	bin := bundle + desktopCLI
	if err := os.MkdirAll(filepath.Dir(bin), 0o755); err != nil {
		t.Fatal(err)
	}
	data := "<plist><dict><key>CFBundleShortVersionString</key><string>" + version + "</string></dict></plist>"
	if err := os.WriteFile(filepath.Join(bundle, "Contents", "Info.plist"), []byte(data), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(bin, nil, 0o755); err != nil {
		t.Fatal(err)
	}
	return bin
}
