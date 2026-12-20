package omni

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
)

func TestPlatformEnvKernelCache(t *testing.T) {
	cache := t.TempDir()
	t.Setenv("LocalAppData", cache)
	bin := t.TempDir()
	if err := os.WriteFile(filepath.Join(bin, "mlx.dll"), []byte("one build"), 0o644); err != nil {
		t.Fatal(err)
	}
	stale := filepath.Join(cache, "Voxt", "mlx-kernels", "another-build")
	if err := os.MkdirAll(stale, 0o755); err != nil {
		t.Fatal(err)
	}
	env := platformEnv(nil, filepath.Join(bin, "qwen3_asr_server.exe"))
	root := filepath.Join(cache, "Voxt", "mlx-kernels") + string(filepath.Separator)
	if len(env) != 1 || !strings.HasPrefix(env[0], "MLX_PTX_CACHE_DIR="+root) {
		t.Fatalf("env %q", env)
	}
	if _, err := os.Stat(stale); !os.IsNotExist(err) {
		t.Errorf("another build's kernels kept: %v", err)
	}
	if env := platformEnv([]string{"mlx_ptx_cache_dir=C:\\mine"}, bin); env != nil {
		t.Errorf("overrode the user's folder: %q", env)
	}
}

// TestRunsOnWindows: Windows offers only what qwen3_asr_server serves.
func TestRunsOnWindows(t *testing.T) {
	for id, want := range map[string]bool{
		models.ASRAccurate: true, models.ASRFast: true, models.VADSilero: true,
		models.ASRWhisperTurbo: false, models.ASRParakeet: false, models.ASRMoss: false,
		"llm.fast": true, // not omni's to say
	} {
		if got := Runs(id); got != want {
			t.Errorf("Runs(%s) = %v", id, got)
		}
	}
}
