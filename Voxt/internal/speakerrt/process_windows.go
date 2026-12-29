package speakerrt

import (
	"os/exec"
	"syscall"
)

func configureSpeaker(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{CreationFlags: 0x08000000, HideWindow: true} // CREATE_NO_WINDOW
}
