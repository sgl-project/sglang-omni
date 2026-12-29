//go:build !windows

package speakerrt

import "os/exec"

func configureSpeaker(*exec.Cmd) {}
