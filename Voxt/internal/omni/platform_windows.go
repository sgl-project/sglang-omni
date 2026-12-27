package omni

import (
	"os"
	"os/exec"
	"path/filepath"
	"sync"
	"syscall"
	"unicode/utf8"
)

// mlxLibrary is MLX's library, beside the servers.
const mlxLibrary = "mlx.dll"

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

// removeOldLibraries empties the folder of libraryFolder's folders once, before
// this Voxt's first: one that crashed left its own there.
var removeOldLibraries sync.Once

// libraryFolder makes the temporary folder of one ExecuTorch server, which is
// deleted once the server has exited ("" when it cannot be made). ExecuTorch
// writes the libraries of a model's programs to the temporary folder and
// deletes each after loading it, which Windows refuses: every start left up to
// 250 MB in the user's.
func libraryFolder() string {
	cache, err := os.UserCacheDir()
	if err != nil {
		return ""
	}
	root := filepath.Join(cache, "Voxt", "executorch-libraries")
	removeOldLibraries.Do(func() { _ = os.RemoveAll(root) })
	if err := os.MkdirAll(root, 0o755); err != nil {
		return ""
	}
	dir, err := os.MkdirTemp(root, "")
	if err != nil {
		return ""
	}
	return dir
}

// cudaEnv is what an MLX server gets to load NVIDIA's DLLs from folder
// (sglang_omni_mlx/native/scripts/mlx-patches-windows/cuda-bin-dir-from-environment.patch);
// without it mlx.dll looks beside itself.
func cudaEnv(folder string) []string {
	if !exists(folder) {
		return nil
	}
	return []string{"MLX_CUDA_BIN_DIR=" + shortPath(folder)}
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
