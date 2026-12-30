//go:build !windows

package harness

import (
	"path/filepath"
	"strings"
	"testing"
)

func TestNativeComputerBundle(t *testing.T) {
	gen := strings.Repeat("a", 64)
	for _, name := range []string{gen, "", strings.Repeat("../", 21) + "a", "unknown"} {
		path, err := computerBundlePath("/signed", []byte(`{"bundle":"`+name+`"}`))
		if (err == nil) != (name == gen) || err == nil && path != filepath.Join("/signed", gen, computerBundle) {
			t.Fatal(name, path, err)
		}
	}
}
