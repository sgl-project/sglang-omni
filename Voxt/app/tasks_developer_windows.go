package main

import (
	"os"
	"os/exec"
	"path/filepath"
	"syscall"
)

// Vocode's Windows places and windows. tasks_developer_other.go has the Mac's.

// systemApplications is Program Files.
func systemApplications() string { return os.Getenv("ProgramFiles") }

// userApplications is the Programs folder in the user's AppData.
func userApplications(home string) string { return filepath.Join(home, "AppData", "Local", "Programs") }

// codeEditors are VS Code and Cursor, where their installers put them.
func codeEditors(home string) []string {
	programs := userApplications(home)
	return []string{filepath.Join(programs, "Microsoft VS Code", "Code.exe"), filepath.Join(programs, "cursor", "Cursor.exe"), filepath.Join(os.Getenv("ProgramFiles"), "Microsoft VS Code", "Code.exe")}
}

// openAsText opens the file in Notepad, which shows any file as text and
// runs nothing.
func openAsText(path string) bool {
	return exec.Command(filepath.Join(os.Getenv("SystemRoot"), "System32", "notepad.exe"), path).Start() == nil
}

// developerScript is PowerShell's script, or cmd's for a batch block.
func developerScript(d *developerResult) (name, text string) { return windowsScript(d) }

// startTerminal runs the script in a new console window that stays open,
// as Terminal's does, never the user's own shell.
func startTerminal(script, folder string) error {
	system := filepath.Join(os.Getenv("SystemRoot"), "System32")
	cmd := exec.Command(filepath.Join(system, "WindowsPowerShell", "v1.0", "powershell.exe"), "-NoLogo", "-NoExit", "-ExecutionPolicy", "Bypass", "-File", script)
	if filepath.Ext(script) == ".cmd" {
		cmd = exec.Command(filepath.Join(system, "cmd.exe"), "/k", script)
	}
	cmd.Dir = folder
	cmd.SysProcAttr = &syscall.SysProcAttr{CreationFlags: createNewConsole}
	return cmd.Start()
}

// createNewConsole is CREATE_NEW_CONSOLE: the command gets a window.
const createNewConsole = 0x00000010
