package harness

import "syscall"

const psFlags = "axeww"

// The Linux syscall package has no Getsid wrapper.
func sessionID(pid int) (int, error) {
	sid, _, err := syscall.Syscall(syscall.SYS_GETSID, uintptr(pid), 0, 0)
	if err != 0 {
		return 0, err
	}
	return int(sid), nil
}
