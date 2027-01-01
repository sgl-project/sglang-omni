// Package taskcommand runs a command of a task on Windows so that it cannot
// read the user's private files.
//
// DeepSeek Harness starts each command through its own runner, which limits
// what the command writes but not what it reads. Voxt's plugin starts this in
// the runner's place, with the runner's arguments, the list of private folders
// and a drive that begins at the task folder.
//
// The command runs in an app container, as a program from the Microsoft Store
// does. Windows opens a file for it only when the user may open it and the
// file also lets in containers, or this task folder's. Windows and most of
// Program Files let in containers. The user's profile, other drives and the
// user's part of the registry do not, so no private folder's permissions
// change. The command also has a desktop of its own, without the user's
// clipboard and screen.
package taskcommand

import (
	"errors"
	"fmt"
	"regexp"
	"slices"
)

// Arg is the first argument that makes Voxt run a command.
const Arg = "task-command"

// options are the arguments of DeepSeek Harness's runner, private and drive.
type options struct {
	workspace string // the task folder
	writeSID  string // the identity that DeepSeek Harness gave write access to it
	// The same for a temporary folder in the profile, which commands cannot use.
	temp, tempSID string
	private       string // a JSON list of folders no command may read
	drive         string // such as V:, the task folder
	command       []string
}

// The runner's identities: they are no user's or group's, so that one in the
// arguments cannot let the command into the profile.
var (
	workspaceSID = regexp.MustCompile(`^S-1-4-\d{1,10}-\d{1,10}$`)
	temporarySID = regexp.MustCompile(`^S-1-4-\d{1,10}-\d{1,10}-1$`)
	driveLetter  = regexp.MustCompile(`^[A-Z]:$`)
)

// parse accepts only a command with write access to its task folder: the one
// form that DeepSeek Harness uses in a task.
func parse(args []string) (options, error) {
	var o options
	var mode string
	fields := map[string]*string{
		"--workspace": &o.workspace, "--temp": &o.temp, "--mode": &mode,
		"--write-sid": &o.writeSID, "--temp-write-sid": &o.tempSID, "--private": &o.private, "--drive": &o.drive,
	}
	for len(args) > 0 && args[0] != "--" {
		field := fields[args[0]]
		if field == nil || *field != "" || len(args) < 2 || args[1] == "" {
			return o, fmt.Errorf("unexpected argument %q", args[0])
		}
		*field = args[1]
		args = args[2:]
	}
	if len(args) < 2 {
		return o, errors.New("no command")
	}
	o.command = args[1:]
	if o.workspace == "" || o.temp == "" || o.private == "" || mode != "workspace-write" ||
		!workspaceSID.MatchString(o.writeSID) || !temporarySID.MatchString(o.tempSID) || !driveLetter.MatchString(o.drive) {
		return o, errors.New("unrecognized sandbox policy")
	}
	return o, nil
}

// prepare adds what a PowerShell command, the form DeepSeek Harness uses, has
// to set itself. Temporary files go to the task folder, as on a Mac: Windows
// gives a container a temporary folder that all tasks would share, whatever
// its environment says. A progress bar reads the console, which a container
// may not, and the command would fail.
func prepare(command []string, drive string) []string {
	last := len(command) - 1
	if last < 1 || command[last-1] != "-Command" {
		return command
	}
	command = slices.Clone(command)
	command[last] = "$env:TEMP = $env:TMP = '" + drive + "\\'; $ProgressPreference = 'SilentlyContinue'; " + command[last]
	return command
}
