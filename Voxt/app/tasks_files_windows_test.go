package main

import "testing"

// A file a task made is opened only if Windows shows it: never a program,
// a script or a shortcut, which it would run.
func TestWindowsRunsWhatItOpens(t *testing.T) {
	for path, runs := range map[string]bool{
		"report.md": false, "notes.txt": false, "page.html": false, "photo.PNG": false,
		"setup.exe": true, "run.BAT": true, "build.cmd": true, "task.ps1": true, "open.lnk": true, "site.url": true,
		"tool.vbs": true, "a.js": true, "install.msi": true, "keys.reg": true, `sub\deep\x.Scr`: true,
	} {
		if windowsRuns(path) != runs {
			t.Errorf("%s: runs %t", path, !runs)
		}
	}
}
