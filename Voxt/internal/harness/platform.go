package harness

import (
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"
)

// Windows never infers process ownership from names, ports, or the working
// directory. On POSIX the existing private session serves the same purpose.
type processJob interface {
	children() (children, error)
	stop(pid int, expected child) error
	terminate()
	close()
}

type pluginStream interface {
	io.ReadWriteCloser
	SetDeadline(time.Time) error
	SetReadDeadline(time.Time) error
}

type pipeAuth struct {
	Path, Token string
}

// In particular, keep user-provided JS hooks, proxy credentials and other
// model keys out of the desktop runtime. The only key is the selected one.
// Windows does not use the Finder/Homebrew PATH or colon separators.
func windowsEnvironment(cfg Config) []string {
	var env []string
	for _, kv := range os.Environ() {
		name, _, _ := strings.Cut(kv, "=")
		switch strings.ToUpper(name) {
		case "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "USERPROFILE", "USERNAME",
			"APPDATA", "LOCALAPPDATA", "TEMP", "TMP", "PROGRAMDATA", "PROGRAMFILES",
			"PROGRAMW6432", "COMSPEC", "PATHEXT", "LANG", "NO_PROXY":
			env = append(env, kv)
		}
	}
	root := os.Getenv("SystemRoot")
	if filepath.IsAbs(root) {
		system := filepath.Join(root, "System32")
		env = append(env, "PATH="+system+";"+filepath.Join(system, "WindowsPowerShell", "v1.0"))
	}
	env = append(env, cfg.Env...)
	return append(env, "DSH_HOME="+cfg.Home, "DSH_PERMISSION_MODE=workspace-write")
}
