package main

import (
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
)

func TestClosed(t *testing.T) {
	user, _ := os.UserHomeDir()
	dir, err := os.MkdirTemp(user, ".bridge-test-")
	if err != nil {
		t.Skip(err)
	}
	defer os.RemoveAll(dir)
	box := closed(dir, "/usr/lib", "/usr/share")
	can := func(command string) bool {
		c := exec.Command(box[0], append(box[1:], "/bin/sh", "-c", command)...)
		c.Dir = dir
		return c.Run() == nil
	}
	for command, want := range map[string]bool{
		"echo a > a.txt && cat a.txt":         true,
		"ls '" + user + "'":                   false,
		"ls ../*":                             false,
		"touch '" + user + "/.bridge-test-x'": false,
		"/usr/bin/osascript -e 1":             false,
	} {
		if can(command) != want {
			t.Errorf("%s: %v", command, !want)
		}
	}
}

// opener opens the app A.app beside it without /usr/bin/open.
const opener = `import ctypes, os, sys
cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
cs = ctypes.CDLL("/System/Library/Frameworks/CoreServices.framework/CoreServices")
make = cf.CFURLCreateFromFileSystemRepresentation
make.restype, make.argtypes = ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long, ctypes.c_bool]
cs.LSOpenCFURLRef.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
app = os.path.abspath("A.app").encode()
sys.exit(1 if cs.LSOpenCFURLRef(make(None, app, len(app), True), None) else 0)`

func TestClosedOpensNoApp(t *testing.T) {
	dir, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	program := filepath.Join(dir, "A.app/Contents/MacOS/a")
	about := `<plist version="1.0"><dict><key>CFBundleExecutable</key><string>a</string><key>CFBundlePackageType</key><string>APPL</string><key>LSBackgroundOnly</key><true/></dict></plist>`
	if err := errors.Join(os.MkdirAll(filepath.Dir(program), 0o755), os.WriteFile(program, []byte("#!/bin/sh\n"), 0o755),
		os.WriteFile(filepath.Join(dir, "A.app/Contents/Info.plist"), []byte(about), 0o644)); err != nil {
		t.Fatal(err)
	}
	opens := func(command ...string) bool {
		c := exec.Command(command[0], append(command[1:], "/usr/bin/python3", "-c", opener)...)
		c.Dir = dir
		return c.Run() == nil
	}
	if !opens("/usr/bin/env") {
		t.Skip("no app can be opened here at all")
	}
	if opens(closed(dir, "/usr/lib", "/usr/share")...) {
		t.Error("an app was opened out of the sandbox")
	}
}
