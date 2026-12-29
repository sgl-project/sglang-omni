package harness

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"time"

	"golang.org/x/sys/windows"
)

// The SDK creates the pipe. Check the server before sending a token or
// user text. The token lives only in the plugin's private staging folder.
func (p *process) connectPlugin(message map[string]string, wait time.Duration) (pluginStream, error) {
	var auth pipeAuth
	raw, err := os.ReadFile(filepath.Join(p.dir, "pipe.json"))
	if err != nil {
		return nil, err
	}
	if json.Unmarshal(raw, &auth) != nil || !strings.HasPrefix(auth.Path, "\\\\.\\pipe\\voxt-dsh-") || auth.Token == "" {
		return nil, os.ErrInvalid
	}
	name, err := windows.UTF16PtrFromString(auth.Path)
	if err != nil {
		return nil, err
	}
	by := time.Now().Add(wait)
	for {
		select {
		case <-p.exited:
			return nil, os.ErrClosed
		default:
		}
		h, err := windows.CreateFile(name, windows.GENERIC_READ|windows.GENERIC_WRITE, 0, nil, windows.OPEN_EXISTING,
			windows.FILE_FLAG_OVERLAPPED|windows.SECURITY_SQOS_PRESENT|windows.SECURITY_IDENTIFICATION, 0)
		if err == nil {
			var owner uint32
			if windows.GetNamedPipeServerProcessId(h, &owner) != nil || owner != uint32(p.cmd.Process.Pid) {
				windows.CloseHandle(h)
				return nil, os.ErrPermission
			}
			message["nonce"] = auth.Token
			return os.NewFile(uintptr(h), auth.Path), nil
		}
		if !errors.Is(err, windows.ERROR_PIPE_BUSY) && !errors.Is(err, windows.ERROR_FILE_NOT_FOUND) {
			return nil, err
		}
		if time.Now().After(by) {
			return nil, os.ErrDeadlineExceeded
		}
		time.Sleep(min(10*time.Millisecond, time.Until(by)))
	}
}
