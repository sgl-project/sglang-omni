//go:build !windows

package main

import (
	"context"
	"os/exec"
	"strconv"
	"strings"
)

// listeningSockets are the TCP listeners of pids, as lsof lists them.
func listeningSockets(ctx context.Context, pids []int) ([]tcpListener, error) {
	list := make([]string, len(pids))
	for i, pid := range pids {
		list[i] = strconv.Itoa(pid)
	}
	out, err := exec.CommandContext(ctx, "/usr/sbin/lsof", "-nP", "-a", "-p", strings.Join(list, ","), "-iTCP", "-sTCP:LISTEN", "-Fpn").Output()
	return parseLsof(string(out)), err
}
