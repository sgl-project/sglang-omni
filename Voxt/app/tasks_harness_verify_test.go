package main

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"
)

// A bundle is verified once until its Info.plist changes; a click asks anew.
func TestHarnessCheckIsKept(t *testing.T) {
	old := verifyHarness
	t.Cleanup(func() { verifyHarness = old })
	calls, answer := 0, errors.New("unverified")
	verifyHarness = func(context.Context, string) error { calls++; return answer }

	contents := filepath.Join(t.TempDir(), "DeepSeek Harness.app", "Contents")
	if err := os.MkdirAll(filepath.Join(contents, "Resources"), 0o755); err != nil {
		t.Fatal(err)
	}
	plist, bin := filepath.Join(contents, "Info.plist"), filepath.Join(contents, "Resources", "dsh")
	if err := os.WriteFile(plist, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	for range 3 {
		if checkedHarness(bin) != answer {
			t.Fatal("lost the answer")
		}
	}
	if calls != 1 {
		t.Fatalf("verified %d times", calls)
	}
	later := time.Now().Add(time.Hour)
	if err := os.Chtimes(plist, later, later); err != nil {
		t.Fatal(err)
	}
	answer = nil
	if checkedHarness(bin) != nil || checkedHarness(bin) != nil || calls != 2 {
		t.Fatalf("a changed bundle: verified %d times", calls)
	}
	answer = errors.New("broke later")
	if checkHarness(context.Background(), bin) != answer || checkedHarness(bin) != answer {
		t.Fatal("a fresh check is not kept")
	}
}
