package harness

import (
	"crypto/rand"
	"errors"
	"os"
	"path/filepath"
	"time"
	"unsafe"

	"golang.org/x/sys/windows"
)

// pluginTemp holds the plugin's folder, in the user's own temporary folder.
// Its name is random, and so is the pipe's, which is named after it.
func pluginTemp() (string, error) { return os.MkdirTemp("", "dsh-"+rand.Text()+"-") }

// socketPath is where the plugin answers. Node serves a named pipe, not a
// Unix socket, on Windows: the pipe's default security lets only this user,
// the administrators and the system write to it.
func socketPath(dir string) string { return `\\.\pipe\voxt-` + filepath.Base(dir) }

// procWaitNamedPipe is a call x/sys/windows has no wrapper for.
var procWaitNamedPipe = kernel32.NewProc("WaitNamedPipeW")

var errNotRuntime = errors.New("task plugin pipe is not the runtime's")

// dialPlugin opens the pipe, which must be served by the runtime this
// session started (server): any program can make a pipe by a name.
func dialPlugin(path string, wait time.Duration, server int) (pluginConn, error) {
	name, err := windows.UTF16PtrFromString(path)
	if err != nil {
		return nil, err
	}
	by := time.Now().Add(wait)
	for {
		// Identification only: the server may not act as this user.
		h, err := windows.CreateFile(name, windows.GENERIC_READ|windows.GENERIC_WRITE, 0, nil, windows.OPEN_EXISTING,
			windows.FILE_FLAG_OVERLAPPED|windows.SECURITY_SQOS_PRESENT|windows.SECURITY_IDENTIFICATION, 0)
		if err == nil {
			var pid uint32
			if windows.GetNamedPipeServerProcessId(h, &pid) != nil || int(pid) != server {
				_ = windows.CloseHandle(h)
				return nil, errNotRuntime
			}
			return os.NewFile(uintptr(h), path), nil
		}
		// All instances are taken: Node makes another after each accept.
		left := time.Until(by)
		if err != windows.ERROR_PIPE_BUSY || left <= 0 {
			return nil, err
		}
		_, _, _ = procWaitNamedPipe.Call(uintptr(unsafe.Pointer(name)), uintptr(min(left, 100*time.Millisecond).Milliseconds()+1))
	}
}
