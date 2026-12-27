//go:build windows || linux

package omni

import (
	"fmt"
	"hash/fnv"
	"os"
	"path/filepath"
	"strings"
	"time"
)

// DefaultStartTimeout is Config.StartTimeout's zero value. A cold first load
// on CUDA compiles the quantized matmuls with NVRTC: 100 s on a desktop CPU.
const DefaultStartTimeout = 10 * time.Minute

// WarmOnInstall: a speech model starts loading once its download ends, so
// that the cold load's compile (DefaultStartTimeout) is not at its first
// session.
const WarmOnInstall = true

// platformEnv keeps MLX's compiled CUDA kernels in Voxt's cache folder,
// unless env names a folder for them: their default is in the temporary
// folder, which Storage Sense, Disk Cleanup or a restart empties, and each
// first load after that compiles them again (minutes). MLX finds a kernel
// there by its name only, so each build of the runtime (its mlxLibrary beside
// binary) gets its own folder: another build's kernel of that name may differ.
// The older builds' folders of binary's install are removed; another install's
// (a developer's second build) are kept.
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
	h := fnv.New32a()
	_, _ = h.Write([]byte(strings.ToLower(filepath.Dir(binary))))
	install := fmt.Sprintf("%08x-", h.Sum32())
	build := install + "unknown"
	if fi, err := os.Stat(filepath.Join(filepath.Dir(binary), mlxLibrary)); err == nil {
		build = fmt.Sprintf("%s%x-%x", install, fi.Size(), fi.ModTime().Unix())
	}
	root := filepath.Join(dir, "Voxt", "mlx-kernels")
	if old, err := os.ReadDir(root); err == nil {
		for _, e := range old {
			if strings.HasPrefix(e.Name(), install) && e.Name() != build {
				_ = os.RemoveAll(filepath.Join(root, e.Name()))
			}
		}
	}
	cache := filepath.Join(root, build)
	// Note (Jiaxin Deng): a short path needs the folder to exist.
	_ = os.MkdirAll(cache, 0o755)
	return []string{"MLX_PTX_CACHE_DIR=" + shortPath(cache)}
}

// kindEnv is what the servers of kind get besides. No server uses cuDNN, which
// the Windows runtime does not ship: its attention builds a graph on the CPU
// for each length of the text and audio so far, about 50 ms each, and a
// dictation has a new length at each step. A recording's first transcription
// took about four times as long with it.
//
// Silero also runs without CUDA graphs. MLX keeps one for each shape of work,
// and each recording Silero checks has another length: 50 checks took 3.3 GB
// that stayed taken, and over a long meeting the server reached 19 GB, Windows
// ran out of memory to commit and every transcription failed. Without graphs
// it stays the same size and as fast; the speech models are half as fast
// without them.
func kindEnv(kind string) []string {
	env := []string{"MLX_CUDA_USE_CUDNN=0"}
	if kind == kindSileroVAD {
		env = append(env, "MLX_USE_CUDA_GRAPHS=0")
	}
	return env
}

// Runs reports whether this platform's runtime serves model id (true for
// a model that is not omni's): the CUDA ones build the speech
// recognition servers.
func Runs(id string) bool {
	s, ok := Lookup(id)
	if !ok {
		return true
	}
	switch s.Kind {
	case kindQwen3ASR, kindSileroVAD, kindParakeet, kindSenseVoice, kindCohere, kindNemotron, kindMoss:
		return true
	case kindWhisper:
		// Note (Jiaxin Deng): on CUDA, Whisper Large v3 and Small decode wrong
		// text without a language hint (no language token); Turbo does not.
		return strings.TrimSuffix(id, mlxSuffix) == ASRWhisperTurbo
	default:
		return false
	}
}
