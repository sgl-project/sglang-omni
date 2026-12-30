package main

// What this Mac is (from AudioSmith): macOS version, chip, memory, cores,
// for Settings → Diagnostics and bug reports. Read once, in the background
// (sysctl and sw_vers on macOS; sysinfo_windows.go; /proc on Linux, for development).

import (
	"bufio"
	"fmt"
	"os"
	"os/exec"
	"runtime"
	"strconv"
	"strings"
)

// sysInfo describes the machine.
type sysInfo struct {
	OS     string // "macOS 15.4"
	Chip   string // "Apple M4"
	Memory int64  // bytes
	Cores  int
	Arch   string // "arm64"
	// GPUs are the graphics cards. Only Windows reads them.
	GPUs []gpuInfo
}

// gpuInfo is one graphics card.
type gpuInfo struct {
	Name   string // "NVIDIA GeForce RTX 3050"
	Driver string // Windows' version of the driver, "32.0.16.1742"
	Memory int64  // the card's own, in bytes; 0 when its driver writes no 64-bit size
}

// String is, for example, "NVIDIA GeForce RTX 3050 · 8 GB · driver 617.42".
func (g gpuInfo) String() string {
	s := g.Name
	if g.Memory > 0 {
		s += fmt.Sprintf(" · %d GB", wholeGB(g.Memory))
	}
	if g.Driver != "" {
		s += " · driver " + g.driverVersion()
	}
	return s
}

// driverVersion is the version the card's maker shows. NVIDIA's is the last
// five digits of Windows': 32.0.16.1742 is 617.42 in nvidia-smi.
func (g gpuInfo) driverVersion() string {
	var major, minor, branch, build int
	if n, _ := fmt.Sscanf(g.Driver, "%d.%d.%d.%d", &major, &minor, &branch, &build); n < 4 || !strings.HasPrefix(g.Name, "NVIDIA") {
		return g.Driver
	}
	version := branch%10*10000 + build
	return fmt.Sprintf("%d.%02d", version/100, version%100)
}

// readSysInfo asks the system (it runs commands: not on the UI thread).
var readSysInfo = func() sysInfo {
	s := sysInfo{Cores: runtime.NumCPU(), Arch: runtime.GOARCH}
	switch runtime.GOOS {
	case "darwin":
		if v := macOSProductVersion(); v != "" {
			s.OS = "macOS " + v
		}
		s.Chip = systemValue("/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string")
		s.Memory, _ = strconv.ParseInt(systemValue("/usr/sbin/sysctl", "-n", "hw.memsize"), 10, 64)
	case "linux":
		s.OS = "Linux"
		if f, err := os.Open("/etc/os-release"); err == nil {
			sc := bufio.NewScanner(f)
			for sc.Scan() {
				if v, ok := strings.CutPrefix(sc.Text(), "PRETTY_NAME="); ok {
					s.OS = strings.Trim(v, `"`)
				}
			}
			f.Close()
		}
		if f, err := os.Open("/proc/cpuinfo"); err == nil {
			sc := bufio.NewScanner(f)
			for sc.Scan() {
				if k, v, ok := strings.Cut(sc.Text(), ":"); ok && strings.TrimSpace(k) == "model name" {
					s.Chip = strings.TrimSpace(v)
					break
				}
			}
			f.Close()
		}
		if f, err := os.Open("/proc/meminfo"); err == nil {
			sc := bufio.NewScanner(f)
			for sc.Scan() {
				if v, ok := strings.CutPrefix(sc.Text(), "MemTotal:"); ok {
					kb, _ := strconv.ParseInt(strings.TrimSpace(strings.TrimSuffix(strings.TrimSpace(v), "kB")), 10, 64)
					s.Memory = kb << 10
				}
			}
			f.Close()
		}
	default:
		readPlatformSysInfo(&s)
	}
	return s
}

func macOSProductVersion() string {
	return systemValue("/usr/bin/sw_vers", "-productVersion")
}

func systemValue(name string, args ...string) string {
	out, err := exec.Command(name, args...).Output()
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(out))
}

// MemoryGB is the memory in whole GB (as Apple sells it).
func (s sysInfo) MemoryGB() int { return wholeGB(s.Memory) }

func wholeGB(bytes int64) int { return int((bytes + (1 << 29)) >> 30) }

// loadSysInfo reads the machine once (in the background).
func (a *app) loadSysInfo() {
	if a.sys != nil || a.sysLoading {
		return
	}
	a.sysLoading = true
	a.async(func() {
		s := readSysInfo()
		a.post(func() { a.sys, a.sysLoading = &s, false })
	})
}
