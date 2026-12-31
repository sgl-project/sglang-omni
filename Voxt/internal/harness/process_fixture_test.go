package harness

import (
	"io"
	"os"
	"os/exec"
)

// testProcess is a runtime that writes to w; the test itself serves its
// plugin, so it names this process as the plugin's server.
func testProcess(w io.Writer) *process {
	p := &process{cmd: &exec.Cmd{Process: &os.Process{Pid: os.Getpid()}}}
	if w != nil {
		p.conn = newConn(w)
	}
	return p
}
