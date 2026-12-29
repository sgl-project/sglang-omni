//go:build windows

package main

import (
	"strings"
	"testing"
)

func TestSysInfoOnWindows(t *testing.T) {
	s := readSysInfo()
	if !strings.HasPrefix(s.OS, "Windows 1") || s.Chip == "" || s.MemoryGB() == 0 {
		t.Fatalf("the diagnostics miss the version, chip or memory: %+v", s)
	}
	if len(s.GPUs) == 0 {
		t.Fatal("the diagnostics miss the graphics card")
	}
	for _, gpu := range s.GPUs {
		if gpu.Name == "" || gpu.Driver == "" {
			t.Errorf("a graphics card has no name or driver: %+v", gpu)
		}
		t.Log(gpu)
	}
	t.Logf("%+v, %d GB", s, s.MemoryGB())
}

func TestWindowsVersion(t *testing.T) {
	for _, c := range []struct {
		build    uint32
		release  string
		revision uint64
		want     string
	}{
		{19045, "22H2", 6466, "Windows 10 22H2 (19045.6466)"},
		{22000, "21H2", 1, "Windows 11 21H2 (22000.1)"},
		{17763, "", 5, "Windows 10 (17763.5)"},
	} {
		if got := windowsVersion(c.build, c.release, c.revision); got != c.want {
			t.Errorf("build %d is %q, not %q", c.build, got, c.want)
		}
	}
}
