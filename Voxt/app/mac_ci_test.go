package main

import (
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

func TestMacCIVendorsMyGoOnMacOS(t *testing.T) {
	data, err := os.ReadFile("../.github/workflows/mac-ci.yaml")
	if err != nil {
		t.Fatal(err)
	}
	workflow := strings.ReplaceAll(string(data), "\r\n", "\n") // a CRLF checkout on Windows
	if !strings.Contains(workflow, "run_voxt_helper: ${{") || !strings.Contains(workflow, "steps.pr.outputs.has_voxt_helper_changes") {
		t.Error("Mac CI does not connect its Voxt-job output to preflight")
	}
	selection := ""
	if start := strings.Index(workflow, `core.setOutput("has_voxt_helper_changes",`); start >= 0 {
		selection = workflow[start:]
		if end := strings.Index(selection, ");"); end >= 0 {
			selection = selection[:end]
		}
	}
	// Every Voxt code change selects the job; the no-label bypass is for
	// documentation only, never for app code.
	if !strings.Contains(selection, `hasChangesUnder("Voxt/")`) {
		t.Error("Mac CI does not select the Voxt job for every Voxt code change")
	}
	if !strings.Contains(workflow, "voxt_docs_only") || strings.Contains(workflow, "voxt_app_only") {
		t.Error("Mac CI does not limit its no-label bypass to Voxt's documentation")
	}
	start := strings.Index(workflow, "  voxtnew-swift:\n")
	if start < 0 {
		t.Fatal("Mac CI has no Voxt job")
	}
	job := strings.Join(strings.Fields(workflow[start:]), " ")
	for _, want := range []string{
		"needs: [preflight]",
		"if: >- (success() || github.event_name == 'workflow_dispatch' || github.event_name == 'schedule') && " +
			"!cancelled() && needs.preflight.result == 'success' && " +
			"needs.preflight.outputs.approved == 'true' && needs.preflight.outputs.run_mac == 'true' && " +
			"needs.preflight.outputs.run_voxt_helper == 'true'",
		"runs-on: macos-26",
		"working-directory: Voxt",
		"go-version-file: Voxt/go.mod",
		"run: scripts/vendor-mygo.sh --check",
	} {
		if !strings.Contains(job, want) {
			t.Errorf("the macOS Voxt job does not contain %q", want)
		}
	}
	linuxCI, err := os.ReadFile("../.github/workflows/voxtnew-ci.yaml")
	if err != nil {
		t.Fatal(err)
	}
	if count := strings.Count(string(linuxCI), `".github/workflows/mac-ci.yaml"`); count != 2 {
		t.Errorf("Voxt CI has %d mac-ci.yaml path filters, want pull-request and push filters", count)
	}
}

// TestMacCITestsTheAppInEitherLayout: Mac CI runs from main over a PR's code
// (pull_request_target), so its Go steps test the app's package wherever the
// PR has it: Voxt/, or Voxt/app/ once the Go files move there.
func TestMacCITestsTheAppInEitherLayout(t *testing.T) {
	data, err := os.ReadFile("../.github/workflows/mac-ci.yaml")
	if err != nil {
		t.Fatal(err)
	}
	workflow := string(data)
	tests := regexp.MustCompile(`(?m)^\s*go test .*$`).FindAllString(workflow, -1)
	if len(tests) == 0 {
		t.Fatal("Mac CI runs no go test")
	}
	for _, line := range tests {
		if !strings.Contains(line, `-v "$VOXT_APP"`) {
			t.Errorf("Mac CI tests a fixed package: %s", strings.TrimSpace(line))
		}
	}
	step := regexp.MustCompile(`(?m)^\s*run: (if \[ -d app \].*VOXT_APP.*)$`).FindStringSubmatch(workflow)
	if step == nil {
		t.Fatal("Mac CI has no step that sets VOXT_APP")
	}
	for _, c := range []struct {
		app  bool
		want string
	}{{false, "VOXT_APP=."}, {true, "VOXT_APP=./app"}} {
		dir := t.TempDir()
		if c.app {
			if err := os.Mkdir(filepath.Join(dir, "app"), 0o755); err != nil {
				t.Fatal(err)
			}
		}
		env := filepath.Join(dir, "env")
		cmd := exec.Command("bash", "-c", step[1])
		cmd.Dir, cmd.Env = dir, append(os.Environ(), "GITHUB_ENV="+env)
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("%v: %s", err, out)
		}
		got, _ := os.ReadFile(env)
		if strings.TrimSpace(string(got)) != c.want {
			t.Errorf("app/ %v: GITHUB_ENV has %q, want %q", c.app, got, c.want)
		}
	}
}
