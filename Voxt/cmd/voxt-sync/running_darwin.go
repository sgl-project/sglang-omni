package main

import "golang.org/x/sys/unix"

func running() (bool, error) {
	processes, err := unix.SysctlKinfoProcSlice("kern.proc.all")
	if err != nil {
		return false, err
	}
	for _, p := range processes {
		if clientName(unix.ByteSliceToString(p.Proc.P_comm[:])) {
			return true, nil
		}
	}
	return false, nil
}

func hideInput(fd uintptr) (func() error, error) {
	state, err := unix.IoctlGetTermios(int(fd), unix.TIOCGETA)
	if err != nil {
		return nil, err
	}
	quiet := *state
	quiet.Lflag &^= unix.ECHO
	if err := unix.IoctlSetTermios(int(fd), unix.TIOCSETA, &quiet); err != nil {
		return nil, err
	}
	return func() error { return unix.IoctlSetTermios(int(fd), unix.TIOCSETA, state) }, nil
}
