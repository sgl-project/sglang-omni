package taskcommand

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

func TestParse(t *testing.T) {
	good := []string{
		"--workspace", `C:\Users\u\Voxt Tasks`, "--temp", `C:\t\dsh-1`, "--mode", "workspace-write",
		"--write-sid", "S-1-4-12-34", "--temp-write-sid", "S-1-4-56-78-1", "--private", `C:\t\private.json`, "--drive", "V:",
		"--", "pwsh.exe", "-Command", "echo -- --mode",
	}
	o, err := parse(good)
	if err != nil {
		t.Fatal(err)
	}
	if o.workspace != good[1] || o.temp != good[3] || o.private != good[11] || o.drive != "V:" || !slices.Equal(o.command, good[15:]) {
		t.Fatalf("parsed %+v", o)
	}
	with := func(i int, value string) []string {
		args := slices.Clone(good)
		args[i] = value
		return args
	}
	for name, args := range map[string][]string{
		"nothing":                 nil,
		"no command":              good[:15],
		"another mode":            with(5, "danger-full-access"),
		"read-only":               with(5, "read-only"),
		"an unknown argument":     with(4, "--shell"),
		"an argument twice":       with(2, "--workspace"),
		"no private folders":      append(slices.Clone(good[:10]), good[12:]...),
		"no drive":                append(slices.Clone(good[:12]), good[14:]...),
		"a folder as the drive":   with(13, `C:\Users`),
		"a user's identity":       with(7, "S-1-5-21-1-2-3-1001"),
		"the group of all users":  with(9, "S-1-5-32-545"),
		"the runner's, extended":  with(7, "S-1-4-12-34-56"),
		"two identities in one":   with(7, "S-1-4-12-34\nS-1-5-32-545"),
		"a value that is missing": {"--workspace"},
	} {
		if _, err := parse(args); err == nil {
			t.Errorf("%s: accepted %q", name, args)
		}
	}
}

func TestPrepare(t *testing.T) {
	command := []string{"powershell.exe", "-Command", "dir"}
	if got := prepare(command, "V:"); got[2] != `$env:TEMP = $env:TMP = 'V:\'; $ProgressPreference = 'SilentlyContinue'; dir` || command[2] != "dir" {
		t.Errorf("%q from %q", got, command)
	}
	for _, other := range [][]string{{"git"}, {"git", "status"}, {"cmd", "/c", "dir"}} {
		if got := prepare(other, "V:"); !slices.Equal(got, other) {
			t.Errorf("%q became %q", other, got)
		}
	}
}

func TestPrivateFolders(t *testing.T) {
	dir := t.TempDir()
	system, home := filepath.Join(dir, "Windows"), filepath.Join(dir, "home")
	file := filepath.Join(dir, "private.json")
	read := func(paths ...string) ([]string, error) {
		data, err := json.Marshal(paths)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(file, data, 0o600); err != nil {
			t.Fatal(err)
		}
		return privateFolders(file, []string{system})
	}
	keys := filepath.Join(home, ".ssh")
	if got, err := read(system, keys); err != nil || !slices.Equal(got, []string{keys}) {
		t.Errorf("private folders %q, %v", got, err)
	}
	if got, err := read(system); err == nil {
		t.Errorf("nothing to protect was accepted: %q", got)
	}
	for dir, want := range map[string]string{
		home:                          keys, // holds it
		filepath.Join(home, ".SSH"):   keys,
		filepath.Join(keys, "sub"):    keys, // is in it
		filepath.Join(home, ".ssh-2"): "",
		filepath.Join(home, "tasks"):  "",
	} {
		if got := within([]string{keys}, dir); got != want {
			t.Errorf("within %s: %q, want %q", dir, got, want)
		}
	}
}
