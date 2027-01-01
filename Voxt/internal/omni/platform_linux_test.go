package omni

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TestLinuxKernelCache: MLX's compiled kernels go to Voxt's cache folder,
// another one for each build of the runtime.
func TestLinuxKernelCache(t *testing.T) {
	cache := t.TempDir()
	t.Setenv("XDG_CACHE_HOME", cache)
	bin := t.TempDir()
	server := filepath.Join(bin, "qwen3_asr_server")
	write := func(build string) string {
		if err := os.WriteFile(filepath.Join(bin, "libmlx.so"), []byte(build), 0o644); err != nil {
			t.Fatal(err)
		}
		env := platformEnv(nil, server)
		if len(env) != 1 || !strings.HasPrefix(env[0], "MLX_PTX_CACHE_DIR="+filepath.Join(cache, "Voxt", "mlx-kernels")) {
			t.Fatalf("env %q", env)
		}
		return strings.TrimPrefix(env[0], "MLX_PTX_CACHE_DIR=")
	}
	first := write("one build")
	second := write("another build")
	if first == second {
		t.Errorf("two builds share %q", first)
	}
	if _, err := os.Stat(first); !os.IsNotExist(err) {
		t.Errorf("the older build's kernels kept: %v", err)
	}
	if env := platformEnv([]string{"MLX_PTX_CACHE_DIR=/mine"}, server); env != nil {
		t.Errorf("overrode the user's folder: %q", env)
	}
}
