package main

import (
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

var addressScheme = regexp.MustCompile(`(?i)https?://`)

// A click may outlive its card. Rebuild the current offer before using it.
func (a *app) developerTarget(d *developerResult) *taskItem {
	if d == nil {
		return nil
	}
	item := a.task(d.task)
	if item == nil || !item.atRest() || !taskGives(item.snap) || item.dir != d.folder || !filepath.IsAbs(item.dir) {
		return nil
	}
	current := taskAnswerWithVideo(item.snap)
	current.developer(item.snap.Result, item.id, item.dir)
	offer := current.dev
	if offer == nil || offer.raw != d.raw || offer.kind != d.kind || offer.language != d.language {
		return nil
	}
	return item
}

func (a *app) prepareDeveloperFollowUp(id, items string) {
	item := a.task(id)
	if item == nil || !item.atRest() || a.tasks.sending || a.taskVoiceOnCard() {
		return
	}
	a.talkToTask(id)
	if a.tasks.to != id || a.tasksUI.draft != "" || a.tasks.selection.Text != "" {
		return
	}
	// The task wrote the items. An address in the user's words would open that site without a question.
	a.tasksUI.draft = i18n.T("Continue with these items:") + "\n" + addressScheme.ReplaceAllString(items, "")
	a.tasksUI.focusDraft = true
	a.syncTaskPanel()
}

func (a *app) openDeveloperPath(d *developerResult, location string) {
	item := a.developerTarget(d)
	if item == nil {
		return
	}
	name, line := location, ""
	if d.kind == "log" {
		m := devLocation.FindStringSubmatch(location)
		if m == nil || m[0] != location {
			return
		}
		name, line = m[1], m[2]
		if m[3] != "" {
			line += ":" + m[3]
		}
	}
	dir := item.dir
	if filepath.IsAbs(name) {
		name, _ = filepath.Rel(dir, name)
	}
	name = filepath.Clean(name)
	if !filepath.IsLocal(name) || name == "." {
		a.toast(i18n.T("Could not open this file."))
		return
	}
	a.async(func() {
		full := filepath.Join(dir, name)
		info := taskVideoInfo(dir, name)
		a.post(func() {
			if a.developerTarget(d) != item {
				return
			}
			if info == nil {
				a.toast(i18n.T("Could not open this file."))
				return
			}
			// Never use Launch Services to execute a file named only by a reply.
			a.async(func() {
				if line != "" {
					for _, editor := range codeEditors(a.homeDir) {
						if exec.Command(editor, "--goto", full+":"+line).Run() == nil {
							return
						}
					}
				}
				if openAsText(full) {
					return
				}
				a.post(func() { revealInFinder(full) })
			})
		})
	})
}

// windowsScript is a confirmed command as a script that runs in the task
// folder, in a window of its own: PowerShell's, or cmd's for a batch block.
func windowsScript(d *developerResult) (name, text string) {
	if d.language == "cmd" || d.language == "bat" || d.language == "batch" {
		return "Task.cmd", "@echo off\r\ncd /d \"" + d.folder + "\" || exit /b 1\r\n" + d.raw + "\r\n"
	}
	return "Task.ps1", "Set-Location -LiteralPath '" + strings.ReplaceAll(d.folder, "'", "''") + "' -ErrorAction Stop\r\n" + d.raw + "\r\n"
}

// Only the explicit confirmation opens Terminal. Use a private, short-lived
// command file, not AppleScript, keystrokes or the user's current shell.
func terminalScript(d *developerResult) string {
	shell := "/bin/sh"
	switch d.language {
	case "bash":
		shell = "/bin/bash"
	case "zsh":
		shell = "/bin/zsh"
	}
	return "#!" + shell + "\n/bin/rm -f -- \"$0\"\ncd -- '" + strings.ReplaceAll(d.folder, "'", "'\\''") + "' || exit 1\n" + d.raw + "\n"
}

// openDeveloperTerminal runs a confirmed command in a terminal window of
// its own, from a private, short-lived script (developerScript).
var openDeveloperTerminal = func(d *developerResult) error {
	dir, err := os.MkdirTemp("", "Voxt-")
	if err != nil {
		return err
	}
	name, text := developerScript(d)
	path := filepath.Join(dir, name)
	if err = os.WriteFile(path, []byte(text), 0o700); err == nil {
		err = startTerminal(path, d.folder)
	}
	if err != nil {
		os.RemoveAll(dir) // nothing ran
	} else {
		time.AfterFunc(time.Minute, func() { os.RemoveAll(dir) }) // the shell has read it by then
	}
	return err
}

func (a *app) runDeveloperCommand(d *developerResult) {
	if a.developerTarget(d) == nil || d.kind != "shell" || a.quitting {
		return
	}
	a.async(func() {
		if err := openDeveloperTerminal(d); err != nil {
			a.post(func() { a.toast(i18n.Platform("Could not open Terminal.", "Could not open a PowerShell window.")) })
		}
	})
}
