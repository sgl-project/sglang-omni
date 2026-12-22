package omni

import (
	"fmt"
	"hash/fnv"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"syscall"
	"time"
	"unicode/utf8"
)

// DefaultStartTimeout is Config.StartTimeout's zero value. A cold first load
// on CUDA compiles the quantized matmuls with NVRTC: 100 s on a desktop CPU.
const DefaultStartTimeout = 10 * time.Minute

// WarmOnInstall: a speech model starts loading once its download ends, so
// that the cold load's compile (DefaultStartTimeout) is not at its first
// session.
const WarmOnInstall = true

// platformEnv keeps MLX's compiled CUDA kernels in Voxt's cache folder,
// unless env names a folder for them: their default, %TEMP%\mlx, is what
// Storage Sense and Disk Cleanup empty, and each first load after that
// compiles them again (minutes). MLX finds a kernel there by its name
// only, so each build of the runtime (its mlx.dll beside binary) gets its
// own folder: another build's kernel of that name may differ. The older
// builds' folders of binary's install are removed; another install's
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
	if fi, err := os.Stat(filepath.Join(filepath.Dir(binary), "mlx.dll")); err == nil {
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

// kindEnv is what the servers of kind get besides: Silero runs without CUDA
// graphs. MLX keeps one for each shape of work, and each recording Silero
// checks has another length: 50 checks took 3.3 GB that stayed taken, and
// over a long meeting the server reached 19 GB, Windows ran out of memory
// to commit and every transcription failed. Without graphs it stays the
// same size and as fast; the speech models are half as fast without them.
func kindEnv(kind string) []string {
	if kind == kindSileroVAD {
		return []string{"MLX_USE_CUDA_GRAPHS=0"}
	}
	return nil
}

// shortPath is p's 8.3 form when p is not ASCII (p itself when it has
// none): the servers, and NVRTC reading MLX's headers, take paths in the
// ANSI code page, which a user name in another script is not in.
func shortPath(p string) string {
	ascii := true
	for i := 0; i < len(p); i++ {
		ascii = ascii && p[i] < utf8.RuneSelf
	}
	u, err := syscall.UTF16FromString(p)
	if ascii || err != nil {
		return p
	}
	// Note (Jiaxin Deng): a short name can be longer than its long one (a Thai
	// letter gets six); a buffer too small returns the size it needs.
	buf := make([]uint16, len(u))
	for {
		n, err := syscall.GetShortPathName(&u[0], &buf[0], uint32(len(buf)))
		if err != nil || n == 0 {
			return p
		}
		if int(n) < len(buf) {
			return syscall.UTF16ToString(buf[:n])
		}
		buf = make([]uint16, n)
	}
}

// Runs reports whether this platform's runtime serves model id (true for
// a model that is not omni's): the Windows one builds the speech
// recognition servers.
func Runs(id string) bool {
	s, ok := Lookup(id)
	if !ok {
		return true
	}
	switch s.Kind {
	case kindQwen3ASR, kindSileroVAD, kindXASR, kindParakeet, kindSenseVoice, kindCohere, kindNemotron, kindMoss:
		return true
	case kindWhisper:
		// Note (Jiaxin Deng): on CUDA, Whisper Large v3 and Small decode wrong
		// text without a language hint (no language token); Turbo does not.
		return id == ASRWhisperTurbo
	default:
		return false
	}
}

// createNoWindow is CREATE_NO_WINDOW: the process gets a console no
// window shows.
const createNoWindow = 0x08000000

// noWindow starts cmd without a console window: the servers are console
// programs, and Voxt (a GUI program, no console of its own) would otherwise
// open one window per server. Their stdin and stdout are pipes either way.
func noWindow(cmd *exec.Cmd) {
	if cmd.SysProcAttr == nil {
		cmd.SysProcAttr = &syscall.SysProcAttr{}
	}
	cmd.SysProcAttr.CreationFlags |= createNoWindow
	cmd.SysProcAttr.HideWindow = true
}
