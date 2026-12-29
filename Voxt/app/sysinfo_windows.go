//go:build windows

package main

import (
	"fmt"
	"strings"
	"unsafe"

	"golang.org/x/sys/windows"
	"golang.org/x/sys/windows/registry"
)

var getPhysicallyInstalledSystemMemory = windows.NewLazySystemDLL("kernel32.dll").NewProc("GetPhysicallyInstalledSystemMemory")

// readPlatformSysInfo fills in the Windows version, processor and memory.
func readPlatformSysInfo(s *sysInfo) {
	s.OS = "Windows"
	if key, err := registry.OpenKey(registry.LOCAL_MACHINE, `SOFTWARE\Microsoft\Windows NT\CurrentVersion`, registry.QUERY_VALUE); err == nil {
		release, _, _ := key.GetStringValue("DisplayVersion")
		revision, _, _ := key.GetIntegerValue("UBR")
		key.Close()
		s.OS = windowsVersion(windows.RtlGetVersion().BuildNumber, release, revision)
	}
	if key, err := registry.OpenKey(registry.LOCAL_MACHINE, `HARDWARE\DESCRIPTION\System\CentralProcessor\0`, registry.QUERY_VALUE); err == nil {
		chip, _, _ := key.GetStringValue("ProcessorNameString")
		key.Close()
		s.Chip = strings.TrimSpace(chip)
	}
	var kilobytes uint64
	if ok, _, _ := getPhysicallyInstalledSystemMemory.Call(uintptr(unsafe.Pointer(&kilobytes))); ok != 0 {
		s.Memory = int64(kilobytes << 10)
	}
}

// windowsVersion is, for example, "Windows 10 22H2 (19045.6466)".
func windowsVersion(build uint32, release string, revision uint64) string {
	// Note (Jiaxin Deng): Windows 11 still calls itself 10.0, and "Windows 10" in the registry's ProductName. Only the build tells.
	name := "Windows 10"
	if build >= 22000 {
		name = "Windows 11"
	}
	if release != "" {
		name += " " + release
	}
	return fmt.Sprintf("%s (%d.%d)", name, build, revision)
}
