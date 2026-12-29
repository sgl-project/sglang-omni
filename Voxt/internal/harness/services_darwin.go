package harness

import "syscall"

const psFlags = "-axEww"

func sessionID(pid int) (int, error) { return syscall.Getsid(pid) }
