package sglive

import (
	"slices"
	"strings"
	"testing"
	"time"

	"golang.org/x/sys/windows"

	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive/sglivetest"
)

// TestGatewayFindsItsFolders: Python and Windows' own libraries look for them in the environment.
func TestGatewayFindsItsFolders(t *testing.T) {
	fake := sglivetest.NewGateway(t, "")
	startGateway(t, Gateway{Program: fake.Program}).Stop()
	env := fake.Runs(t)[0].Env
	for _, name := range []string{"SYSTEMROOT", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "TEMP"} {
		if !slices.ContainsFunc(env, func(v string) bool { return strings.HasPrefix(strings.ToUpper(v), name+"=") }) {
			t.Errorf("no %s in %q", name, env)
		}
	}
}

// TestGatewayOpensNoConsole: Voxt has none, so Windows would show one for Python.
func TestGatewayOpensNoConsole(t *testing.T) {
	if a := (Gateway{Program: "python.exe"}).command(t.Context()).SysProcAttr; a == nil || a.CreationFlags&windows.CREATE_NO_WINDOW == 0 {
		t.Errorf("starts with %+v", a)
	}
}

// TestGatewayIsKilledAtOnce: Windows has no SIGTERM to wait for.
func TestGatewayIsKilledAtOnce(t *testing.T) {
	t.Parallel()
	fake := sglivetest.NewGateway(t, sglivetest.ModeStuck)
	r, began := startGateway(t, Gateway{Program: fake.Program}), time.Now()
	r.Stop()
	if took := time.Since(began); took >= stopWait+termWait {
		t.Errorf("took %v", took)
	}
	noneLeft(t, fake)
}
