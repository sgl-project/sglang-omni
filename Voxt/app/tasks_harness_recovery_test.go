package main

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// A DeepSeek Harness that fails verification has a way out: Voxt installs
// its own copy, uses it, and leaves the user's app as it is.
func TestTaskUnverifiedHarnessRecovers(t *testing.T) {
	a, r := newFirstRunApp(t)
	shared := t.TempDir()
	oldRoot, oldInstall, oldVerify := taskSystemApplications, installHarness, verifyHarness
	taskSystemApplications = shared
	t.Cleanup(func() { taskSystemApplications, installHarness, verifyHarness = oldRoot, oldInstall, oldVerify })
	theirs := writeHarness(t, shared, harness.DesktopVersion)
	verifyHarness = func(_ context.Context, bin string) error {
		if bin == theirs {
			return harness.ErrDesktopInvalid
		}
		return nil
	}
	var ours string
	installHarness = func(_ context.Context, dir, previous string, _ func(int64, int64)) error {
		if previous != "" || dir == shared {
			return errors.New("wrong installation target")
		}
		ours = writeHarness(t, dir, harness.DesktopVersion)
		return nil
	}
	problem := taskDesktopProblem(i18n.CurrentTranslator(), harness.ErrDesktopInvalid)
	if problem.Button == "" {
		t.Fatal("no way out of a failed verification")
	}
	a.fixTask("", problem.Action)
	r.drain(func() bool { return !a.tasks.setup.busy })
	if got, err := a.harnessBinary(); err != nil || got != ours || ours == "" {
		t.Fatalf("runtime after the install: %q, %v (installed %q, %v)", got, err, ours, a.tasks.setup.err)
	}
	if _, err := os.Stat(filepath.Join(theirs)); err != nil {
		t.Fatalf("the user's app changed: %v", err)
	}
}

// writeHarness puts a DeepSeek Harness bundle of version in dir.
func writeHarness(t *testing.T, dir, version string) string {
	t.Helper()
	bundle := filepath.Join(dir, "DeepSeek Harness.app")
	bin := filepath.Join(bundle, "Contents/Resources/runtime/cli/bin/dsh")
	plist := "<plist><dict><key>CFBundleShortVersionString</key><string>" + version + "</string></dict></plist>"
	if err := errors.Join(os.MkdirAll(filepath.Dir(bin), 0o755),
		os.WriteFile(filepath.Join(bundle, "Contents", "Info.plist"), []byte(plist), 0o600),
		os.WriteFile(bin, nil, 0o755)); err != nil {
		t.Fatal(err)
	}
	return bin
}
