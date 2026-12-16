package main

import (
	"os"
	"os/exec"
	"strings"
	"testing"
)

func TestBridgeRequiresExplicitMode(t *testing.T) {
	for _, tc := range []struct {
		flags string
		valid bool
	}{
		{"", false},
		{"-confine=false -review=false", false},
		{"-full-access -review", false},
		{"-full-access -confine", false},
		{"-review", true},
		{"-confine", true},
		{"-review -confine", true},
		{"-full-access", true},
	} {
		t.Run(tc.flags, func(t *testing.T) {
			args := []string{"-address", "unused", "-dir", t.TempDir(), "-home", t.TempDir()}
			cmd := exec.Command(os.Args[0], append(args, strings.Fields(tc.flags)...)...)
			cmd.Env = append(os.Environ(), asBridge+"="+desktopFixture(t), "SGLANG_TASK_PEM=")
			out, err := cmd.CombinedOutput()
			want := "choose -review"
			if tc.valid {
				want = "SGLANG_TASK_PEM"
			}
			if err == nil || !strings.Contains(string(out), want) {
				t.Fatalf("expected %q, got %q (%v)", want, out, err)
			}
		})
	}
}
