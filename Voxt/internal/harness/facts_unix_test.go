//go:build !windows

package harness

import (
	"net"
	"os"
	"path/filepath"
)

func (f *factsSession) startPlugin() {
	t := f.t
	dir, err := os.MkdirTemp("", "voxt") // a socket's path is short
	if err != nil {
		t.Fatal(err)
	}
	l, err := net.Listen("unix", filepath.Join(dir, "s"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _, _ = l.Close(), os.RemoveAll(dir) })
	go func() {
		for {
			c, err := l.Accept()
			if err != nil {
				return
			}
			f.respond(c, "")
			_ = c.Close()
		}
	}()
	f.s.p = &process{conn: newConn(&f.out), dir: dir}
}
