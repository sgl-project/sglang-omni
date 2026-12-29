//go:build !windows

package meeting

import "os/exec"

func configureVoiceEncoder(*exec.Cmd) {}
