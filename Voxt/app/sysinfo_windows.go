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

// readPlatformSysInfo fills in the Windows version, processor, memory and graphics cards.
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
	s.GPUs = readGPUs()
}

// displayAdapters is the device class of graphics cards (GUID_DEVCLASS_DISPLAY).
var displayAdapters = windows.GUID{Data1: 0x4d36e968, Data2: 0xe325, Data3: 0x11ce, Data4: [8]byte{0xbf, 0xc1, 0x08, 0x00, 0x2b, 0xe1, 0x03, 0x18}}

// readGPUs lists the graphics cards in this PC. It asks for the devices that
// are present: the registry also keeps the ones that were taken out.
func readGPUs() []gpuInfo {
	devices, err := windows.SetupDiGetClassDevsEx(&displayAdapters, "", 0, windows.DIGCF_PRESENT, 0, "")
	if err != nil {
		return nil
	}
	defer devices.Close()
	var gpus []gpuInfo
	for i := 0; ; i++ {
		device, err := devices.EnumDeviceInfo(i)
		if err != nil { // no more devices
			return gpus
		}
		var gpu gpuInfo
		if name, err := devices.DeviceRegistryProperty(device, windows.SPDRP_DEVICEDESC); err == nil {
			gpu.Name, _ = name.(string)
		}
		if handle, err := devices.OpenDevRegKey(device, windows.DICS_FLAG_GLOBAL, 0, windows.DIREG_DRV, windows.KEY_QUERY_VALUE); err == nil {
			// A value the driver does not write stays empty, and String leaves it out.
			key := registry.Key(handle)
			gpu.Driver, _, _ = key.GetStringValue("DriverVersion")
			memory, _, _ := key.GetIntegerValue("HardwareInformation.qwMemorySize")
			gpu.Memory = int64(memory)
			key.Close()
		}
		gpus = append(gpus, gpu)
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
