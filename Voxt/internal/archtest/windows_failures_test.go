package archtest

import (
	"os"
	"strings"
	"testing"
)

// windowsKnownFailuresSize is the number of tests
// testdata/windows-known-failures.txt lists: the tests that fail on Windows,
// which Voxt CI's Windows job lets fail (internal/tools/knownfailures).
const windowsKnownFailuresSize = 59

// TestWindowsKnownFailuresOnlyShrink: a test leaves the list when it passes
// on Windows, and lowers this count with it; a new failure is fixed, never
// added to the list.
func TestWindowsKnownFailuresOnlyShrink(t *testing.T) {
	data, err := os.ReadFile("../../testdata/windows-known-failures.txt")
	if err != nil {
		t.Fatal(err)
	}
	entries := 0
	for _, line := range strings.Split(string(data), "\n") {
		if line = strings.TrimSpace(line); line != "" && !strings.HasPrefix(line, "#") {
			entries++
		}
	}
	if entries != windowsKnownFailuresSize {
		t.Errorf("windows-known-failures.txt lists %d tests, want %d: remove the tests that pass on Windows and lower windowsKnownFailuresSize; the list and its size only shrink", entries, windowsKnownFailuresSize)
	}
}
