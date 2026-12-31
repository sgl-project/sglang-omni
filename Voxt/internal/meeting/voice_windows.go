package meeting

import (
	"os/exec"
	"syscall"
)

func configureVoiceEncoder(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{CreationFlags: 0x08000000, HideWindow: true} // CREATE_NO_WINDOW
}
