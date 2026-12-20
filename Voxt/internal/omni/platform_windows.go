package omni

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"
)

// DefaultStartTimeout is Config.StartTimeout's zero value. A cold first load
// on CUDA compiles the quantized matmuls with NVRTC: 100 s on a desktop CPU.
const DefaultStartTimeout = 10 * time.Minute

// platformEnv keeps MLX's compiled CUDA kernels in Voxt's cache folder,
// unless env names a folder for them: their default, %TEMP%\mlx, is what
// Storage Sense and Disk Cleanup empty, and each first load after that
// compiles them again (minutes). MLX finds a kernel there by its name
// only, so each build of the runtime (its mlx.dll beside binary) gets its
// own folder: another build's kernel of that name may differ. The other
// builds' folders are removed.
func platformEnv(env []string, binary string) []string {
	for _, kv := range env {
		if strings.HasPrefix(strings.ToUpper(kv), "MLX_PTX_CACHE_DIR=") {
			return nil
		}
	}
	dir, err := os.UserCacheDir()
	if err != nil {
		return nil
	}
	build := "unknown"
	if fi, err := os.Stat(filepath.Join(filepath.Dir(binary), "mlx.dll")); err == nil {
		build = fmt.Sprintf("%x-%x", fi.Size(), fi.ModTime().Unix())
	}
	root := filepath.Join(dir, "Voxt", "mlx-kernels")
	if old, err := os.ReadDir(root); err == nil {
		for _, e := range old {
			if e.Name() != build {
				_ = os.RemoveAll(filepath.Join(root, e.Name()))
			}
		}
	}
	return []string{"MLX_PTX_CACHE_DIR=" + filepath.Join(root, build)}
}

// Runs reports whether this platform's runtime serves model id (true for
// a model that is not omni's): the Windows one is qwen3_asr_server alone,
// which serves Qwen3-ASR and Silero.
func Runs(id string) bool {
	s, ok := Lookup(id)
	return !ok || servedByQwen(s.Kind)
}
