//go:build !windows

package main

import (
	"context"
	"os/exec"
	"strings"
)

func sayAloud(ctx context.Context, text string) error {
	cmd := exec.CommandContext(ctx, "/usr/bin/say", sayArgs(text)...)
	cmd.Stdin = strings.NewReader(text)
	return cmd.Run()
}
