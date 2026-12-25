package sglivetest

import "golang.org/x/sys/windows"

// alive asks for the exit code: a process that ended can still be opened while
// somebody has a handle of it.
func alive(pid int) bool {
	process, err := windows.OpenProcess(windows.PROCESS_QUERY_LIMITED_INFORMATION, false, uint32(pid))
	if err != nil {
		return false
	}
	defer windows.CloseHandle(process)
	var code uint32
	return windows.GetExitCodeProcess(process, &code) == nil && code == uint32(windows.STATUS_PENDING)
}
