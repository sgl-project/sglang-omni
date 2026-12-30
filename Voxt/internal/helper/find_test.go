package helper

import (
	"os"
	"path/filepath"
	"runtime"
	"testing"
)

func TestFindBundledIgnoresEnv(t *testing.T) {
	dir := t.TempDir()
	name := BinName
	if runtime.GOOS == "windows" {
		name += ".exe"
	}
	write := func(path string) {
		t.Helper()
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte("helper"), 0o755); err != nil {
			t.Fatal(err)
		}
	}

	envBin := filepath.Join(dir, "external", name)
	write(envBin)
	t.Setenv("VOXTNEW_HELPER", envBin)

	// Without a bundled helper, FindBundled must not use VOXTNEW_HELPER.
	if got := FindBundled(filepath.Join(dir, "empty")); got != "" {
		t.Fatalf("FindBundled without bundled helper = %q, want empty", got)
	}
	// With resources empty, FindBundled must not resolve ./helper/<name> from CWD.
	cwd := filepath.Join(dir, "cwd")
	write(filepath.Join(cwd, "helper", name))
	t.Chdir(cwd)
	if got := FindBundled(""); got != "" {
		t.Fatalf("FindBundled with empty resources = %q, want empty (must not read CWD)", got)
	}

	// With a bundled helper present, FindBundled selects it over VOXTNEW_HELPER.
	bundled := filepath.Join(dir, "resources", "helper", name)
	write(bundled)
	if got := FindBundled(filepath.Join(dir, "resources")); got != bundled {
		t.Fatalf("FindBundled with bundled helper = %q, want %q", got, bundled)
	}
	// Find (development mode) still honors VOXTNEW_HELPER.
	if got := Find(filepath.Join(dir, "resources")); got != envBin {
		t.Fatalf("Find with VOXTNEW_HELPER = %q, want %q", got, envBin)
	}
}
