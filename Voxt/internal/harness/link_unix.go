//go:build !windows

package harness

import (
	"net"
	"os"
	"path/filepath"
	"time"
)

// pluginTemp holds the plugin's folder. Its path is short: a socket's
// holds 104 bytes.
func pluginTemp() (string, error) { return os.MkdirTemp("/tmp", "dsh-") }

// socketPath is where the plugin answers: a Unix socket in its folder,
// which only this user can open.
func socketPath(dir string) string { return filepath.Join(dir, "s") }

func dialPlugin(path string, wait time.Duration, _ int) (pluginConn, error) {
	return net.DialTimeout("unix", path, wait)
}
