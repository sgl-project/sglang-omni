package omni

import (
	"os/exec"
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
