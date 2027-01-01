package harness

import (
	"os"
	"path/filepath"
	"testing"

	"golang.org/x/sys/windows"
)

func TestTaskDrive(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "in.txt"), nil, 0o600); err != nil {
		t.Fatal(err)
	}
	there := func(letter string) bool {
		_, err := os.Stat(letter + `\in.txt`)
		return err == nil
	}
	first, closeFirst := openDrive(dir)
	if first == "" || !there(first) {
		t.Fatalf("no drive for the task folder: %q", first)
	}
	second, closeSecond := openDrive(dir + `\`)
	if second != first {
		t.Errorf("one folder has the drives %s and %s", first, second)
	}
	other, closeOther := openDrive(filepath.Dir(dir))
	if other == "" || other == first {
		t.Errorf("another folder has the drive %q", other)
	}
	closeFirst()
	closeFirst()
	if !there(first) {
		t.Error("the drive ended with the first of two tasks")
	}
	closeSecond()
	closeOther()
	if there(first) {
		t.Error("the drive outlived its tasks")
	}
	// Left by a Voxt that was killed, or the user's own.
	if err := defineDrive(0, first, dir); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = defineDrive(windows.DDD_REMOVE_DEFINITION, first, dir) })
	again, closeAgain := openDrive(dir)
	if again != first {
		t.Errorf("made %s although %s was there", again, first)
	}
	if closeAgain(); !there(first) {
		t.Error("removed a drive that it did not make")
	}
}
