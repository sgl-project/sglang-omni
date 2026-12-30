//go:build !windows

package harnesstest

import (
	"path/filepath"
	"testing"
)

// layout is the app bundle's CLI, and its Info.plist with the version.
func layout(_ testing.TB, root, version string) (bin, info, data string) {
	bundle := filepath.Join(root, "DeepSeek Harness.app")
	return filepath.Join(bundle, "Contents", "Resources", "runtime", "cli", "bin", "dsh"),
		filepath.Join(bundle, "Contents", "Info.plist"),
		"<plist><dict><key>CFBundleShortVersionString</key><string>" + version + "</string></dict></plist>"
}
