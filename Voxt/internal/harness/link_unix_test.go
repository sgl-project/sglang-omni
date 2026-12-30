//go:build !windows

package harness

import (
	"io"
	"net"
	"os"
	"path/filepath"
	"testing"
)

type pluginListener struct{ net.Listener }

func (l pluginListener) Accept() (io.ReadWriteCloser, error) { return l.Listener.Accept() }

// listenPlugin serves where a process with the folder dir finds its plugin.
func listenPlugin(t *testing.T) (string, pluginListener) {
	t.Helper()
	dir, err := os.MkdirTemp("", "voxt") // a socket's path is short
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.RemoveAll(dir) })
	l, err := net.Listen("unix", filepath.Join(dir, "s"))
	if err != nil {
		t.Fatal(err)
	}
	return dir, pluginListener{l}
}
