package foldersnap

import (
	"errors"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

// A junction, which any Windows user can make, leads where it points.
func TestRealPathFollowsJunctions(t *testing.T) {
	target := filepath.Join(t.TempDir(), "Target")
	if err := os.Mkdir(target, 0o700); err != nil {
		t.Fatal(err)
	}
	link := filepath.Join(t.TempDir(), "link")
	if out, err := exec.Command("cmd", "/c", "mklink", "/J", link, target).CombinedOutput(); err != nil {
		t.Fatalf("%v: %s", err, out)
	}
	want, err := RealPath(target)
	if err != nil || !strings.EqualFold(want, target) && !strings.HasSuffix(want, `\Target`) {
		t.Fatal(want, err)
	}
	for _, path := range []string{link, strings.ToUpper(link), link + `\`} {
		if got, err := RealPath(path); err != nil || got != want {
			t.Errorf("%s: %q, %v", path, got, err)
		}
	}
	if _, err := RealPath(filepath.Join(link, "missing")); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("missing: %v", err)
	}
	if !SamePath(`C:\Users\A`, `c:\users\a`) || SamePath(`C:\A`, `C:\B`) {
		t.Error("case")
	}
}
