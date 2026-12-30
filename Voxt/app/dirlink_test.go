package main

import (
	"os"
	"os/exec"
	"runtime"
)

// dirLink makes link stand for the folder target: a symbolic link, or on
// Windows a directory junction, which needs no privilege where a symbolic
// link needs Developer Mode or an administrator.
func dirLink(target, link string) error {
	if runtime.GOOS != "windows" {
		return os.Symlink(target, link)
	}
	return exec.Command("cmd", "/c", "mklink", "/J", link, target).Run()
}
