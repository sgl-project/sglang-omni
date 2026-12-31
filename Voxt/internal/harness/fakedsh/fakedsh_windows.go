package fakedsh

import (
	"fmt"
	"io"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"sync"
	"syscall"

	"golang.org/x/sys/windows"
)

// pipeListener serves a named pipe as Node does: an instance waits for the
// next client while one is served.
type pipeListener struct {
	name *uint16
	mu   sync.Mutex
	next windows.Handle // the instance that waits, 0 once closed
}

// Listen serves the plugin's named pipe.
func Listen(path string) (Listener, error) {
	name, err := windows.UTF16PtrFromString(path)
	if err != nil {
		return nil, err
	}
	l := &pipeListener{name: name}
	if l.next, err = l.instance(); err != nil {
		return nil, err
	}
	return l, nil
}

func (l *pipeListener) instance() (windows.Handle, error) {
	return windows.CreateNamedPipe(l.name, windows.PIPE_ACCESS_DUPLEX, windows.PIPE_TYPE_BYTE|windows.PIPE_WAIT, windows.PIPE_UNLIMITED_INSTANCES, 4096, 4096, 0, nil)
}

func (l *pipeListener) Accept() (io.ReadWriteCloser, error) {
	l.mu.Lock()
	h := l.next
	l.mu.Unlock()
	if h == 0 {
		return nil, net.ErrClosed
	}
	if err := windows.ConnectNamedPipe(h, nil); err != nil && err != windows.ERROR_PIPE_CONNECTED {
		return nil, err
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.next == 0 {
		_ = windows.CloseHandle(h)
		return nil, net.ErrClosed
	}
	next, err := l.instance()
	if err != nil {
		return nil, err
	}
	l.next = next
	return pipeConn{os.NewFile(uintptr(h), "plugin"), h}, nil
}

// pipeConn lets the client read all that was written before it is closed.
type pipeConn struct {
	*os.File
	h windows.Handle
}

func (c pipeConn) Close() error {
	_ = windows.FlushFileBuffers(c.h)
	_ = windows.DisconnectNamedPipe(c.h)
	return c.File.Close()
}

// Close lets a waiting Accept return by connecting to it.
func (l *pipeListener) Close() error {
	l.mu.Lock()
	h := l.next
	l.next = 0
	l.mu.Unlock()
	if h == 0 {
		return nil
	}
	if c, err := windows.CreateFile(l.name, windows.GENERIC_READ|windows.GENERIC_WRITE, 0, nil, windows.OPEN_EXISTING, 0, 0); err == nil {
		_ = windows.CloseHandle(c)
	}
	return windows.CloseHandle(h)
}

// A job holds all dsh starts: no group or session of its own.
func ownGroup() *syscall.SysProcAttr   { return &syscall.SysProcAttr{} }
func ownSession() *syscall.SysProcAttr { return &syscall.SysProcAttr{} }

// systemSleep is a system program that runs a minute and does not have
// the marker: ping waits a second between its 61 tries.
func systemSleep() *exec.Cmd {
	return exec.Command(filepath.Join(os.Getenv("SystemRoot"), "System32", "PING.EXE"), "-n", "61", "127.0.0.1")
}

// supervisor starts a program that runs the worker, restarting it once,
// and exits, as the Unix shell does: it says the supervisor's PID, then
// the worker says "ready". Without a shell the fake is both.
func supervisor() *exec.Cmd {
	page := exec.Command(os.Args[0])
	page.Env = append(os.Environ(), Env+"=supervisor")
	return page
}

func supervise() {
	if os.Getenv(Env) == "supervisor" {
		loop := exec.Command(os.Args[0])
		loop.Env = append(os.Environ(), Env+"=supervise")
		loop.Stdout = os.Stdout
		if loop.Start() != nil {
			os.Exit(1)
		}
		fmt.Println(loop.Process.Pid)
		return
	}
	for range 2 {
		worker := exec.Command(os.Args[0])
		worker.Env = append(os.Environ(), Env+"=served")
		worker.Stdout = os.Stdout
		_ = worker.Run()
	}
}
