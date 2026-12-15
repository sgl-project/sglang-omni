package main

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// closed starts a program in a sandbox where the user's own files cannot
// be read: of their home it has dir, home and the runtime only. It writes
// in the first two.
func closed(dir, runtime, home string) []string {
	user, _ := os.UserHomeDir()
	list := func(kind string, paths ...string) string {
		var b strings.Builder
		for _, path := range paths {
			fmt.Fprintf(&b, " (%s %q)", kind, path)
		}
		return b.String()
	}
	// A path is looked up through the folders above it; what else is in
	// them stays closed.
	var above []string
	for _, path := range []string{dir, runtime, home} {
		for path = filepath.Dir(path); path != "/"; path = filepath.Dir(path) {
			above = append(above, path)
		}
	}
	profile := `(version 1) (allow default)` +
		`(deny file-read* (require-all (require-any` + list("subpath", user, "/Users/Shared", "/Volumes") + `) (require-not (require-any` + list("subpath", dir, runtime, home) + `))))` +
		`(allow file-read-metadata` + list("literal", above...) + `)` +
		`(deny file-write* (require-not (require-any` + list("subpath", dir, home, "/private/tmp", "/private/var/folders", "/dev") + `)))` +
		// An app that is opened, or told what to do by an Apple event, runs
		// outside the sandbox: neither is let through, whatever program
		// tries. The list of programs only fails sooner.
		`(deny lsopen) (deny appleevent-send)` +
		`(deny process-exec` + list("literal", "/usr/bin/osascript", "/usr/bin/open", "/usr/bin/mail", "/usr/sbin/sendmail") + `)`
	return []string{"/usr/bin/sandbox-exec", "-p", profile}
}
