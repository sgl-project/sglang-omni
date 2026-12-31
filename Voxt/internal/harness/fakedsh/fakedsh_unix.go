//go:build !windows

package fakedsh

import (
	"io"
	"net"
	"os"
	"os/exec"
	"syscall"
)

type unixListener struct{ net.Listener }

func (l unixListener) Accept() (io.ReadWriteCloser, error) { return l.Listener.Accept() }

// Listen serves the plugin's Unix socket.
func Listen(path string) (Listener, error) {
	l, err := net.Listen("unix", path)
	return unixListener{l}, err
}

func ownGroup() *syscall.SysProcAttr   { return &syscall.SysProcAttr{Setpgid: true} }
func ownSession() *syscall.SysProcAttr { return &syscall.SysProcAttr{Setsid: true} }

// supervisor starts a shell that runs the worker, restarting it once, and
// exits: it says the shell's PID, then the worker says "ready".
func supervisor() *exec.Cmd {
	page := exec.Command("/bin/sh", "-c", `/bin/sh -c '
				echo $$
				for attempt in 1 2; do VOXT_DSH="$MARK" "$0"; done
			' "$0" &`, os.Args[0])
	page.Env = []string{"MARK=" + os.Getenv("VOXT_DSH"), Env + "=served"}
	return page
}

func supervise() {}

// systemSleep is a system program that runs a minute and does not have
// the marker.
func systemSleep() *exec.Cmd {
	page := exec.Command("/bin/sleep", "60")
	page.Env = []string{"PATH=/bin"}
	return page
}
