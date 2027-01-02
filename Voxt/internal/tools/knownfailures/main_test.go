package main

import (
	"bytes"
	"strings"
	"testing"
)

const testModule = "example.com/voxt"

// events writes `go test -json` lines: "pkg Test action" or "pkg - action"
// for the package's own.
func events(lines ...string) string {
	var out strings.Builder
	for _, line := range lines {
		fields := strings.Fields(line)
		pkg, test, action := fields[0], fields[1], fields[2]
		if test == "-" {
			test = ""
		}
		out.WriteString(`{"Action":"` + action + `","Package":"` + testModule + "/" + pkg + `","Test":"` + test + `","Output":"` + strings.Join(fields[3:], " ") + `\n"}` + "\n")
	}
	return out.String()
}

func check(t *testing.T, list, input string) (bool, string) {
	t.Helper()
	known, err := parseList(list)
	if err != nil {
		t.Fatal(err)
	}
	run, err := readEvents(strings.NewReader(input), testModule)
	if err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	good := report(&out, "list.txt", known, run, false)
	return good, out.String()
}

func TestKnownFailuresPass(t *testing.T) {
	good, out := check(t, "# Windows\napp TestA\n", events(
		"app TestA output want-mac",
		"app TestA fail",
		"app TestB pass",
		"app - fail",
	))
	if !good || !strings.Contains(out, "1 failed as listed") {
		t.Fatalf("a listed failure fails the run:\n%s", out)
	}
}

func TestNewFailureFails(t *testing.T) {
	good, out := check(t, "app TestA\n", events(
		"app TestA fail",
		"internal/hotkey TestC output broke-on-windows",
		"internal/hotkey TestC/sub fail",
		"internal/hotkey TestC fail",
		"internal/hotkey - fail",
	))
	if good || !strings.Contains(out, "NEW FAILURE  internal/hotkey TestC") || !strings.Contains(out, "broke-on-windows") {
		t.Fatalf("a new failure passes, or its output is missing:\n%s", out)
	}
	if strings.Contains(out, "TestC/sub") || strings.Contains(out, "(package)") {
		t.Fatalf("a subtest or the package is counted apart from its test:\n%s", out)
	}
}

func TestPassingListedTestFails(t *testing.T) {
	good, out := check(t, "app TestA\napp TestFlaky flaky\napp TestOtherShard\n", events(
		"app TestA pass",
		"app TestFlaky pass",
	))
	if good || !strings.Contains(out, "NOW PASSES   app TestA: remove line 1") {
		t.Fatalf("a listed test that passes is not reported:\n%s", out)
	}
	if strings.Contains(out, "TestFlaky") || strings.Contains(out, "TestOtherShard") {
		t.Fatalf("a flaky test or one that did not run is reported:\n%s", out)
	}
}

func TestPackageFailureWithoutATest(t *testing.T) {
	input := events("internal/omni - output panic:-test-timed-out", "internal/omni - fail")
	good, out := check(t, "", input)
	if good || !strings.Contains(out, "NEW FAILURE  internal/omni (package)") || !strings.Contains(out, "panic:-test-timed-out") {
		t.Fatalf("a package that fails on its own passes:\n%s", out)
	}
	if good, out := check(t, "internal/omni (package)\n", input); !good {
		t.Fatalf("a listed package failure fails the run:\n%s", out)
	}
}

func TestBadList(t *testing.T) {
	for _, list := range []string{"app\n", "app TestA sometimes\n", "app TestA\napp TestA\n"} {
		if _, err := parseList(list); err == nil {
			t.Errorf("parseList(%q) took a bad list", list)
		}
	}
}

func TestNoEvents(t *testing.T) {
	if _, err := readEvents(strings.NewReader("# build failed\n"), testModule); err == nil {
		t.Fatal("a run without events counts as good")
	}
}
