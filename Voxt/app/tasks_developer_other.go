//go:build !windows

package main

import (
	"os/exec"
	"path/filepath"
	"runtime"
)

// Vocode's places and windows on a Mac. tasks_developer_windows.go has
// Windows'.

// systemApplications is the Applications folder.
func systemApplications() string { return "/Applications" }

// userApplications is the user's ~/Applications.
func userApplications(home string) string { return filepath.Join(home, "Applications") }

// codeEditors are VS Code and Cursor, where their installers put them.
func codeEditors(string) []string {
	return []string{"/Applications/Visual Studio Code.app/Contents/Resources/app/bin/code", "/Applications/Cursor.app/Contents/Resources/app/bin/cursor"}
}

// openAsText opens the file in the Mac's text editor.
func openAsText(path string) bool {
	return runtime.GOOS == "darwin" && exec.Command("/usr/bin/open", "-t", path).Run() == nil
}

// developerScript is a Terminal command file.
func developerScript(d *developerResult) (name, text string) {
	return "Task.command", terminalScript(d)
}

// startTerminal opens the command file in Terminal. No AppleScript,
// keystrokes or the user's current shell.
func startTerminal(script, _ string) error {
	return exec.Command("/usr/bin/open", "-a", "/System/Applications/Utilities/Terminal.app", script).Run()
}
