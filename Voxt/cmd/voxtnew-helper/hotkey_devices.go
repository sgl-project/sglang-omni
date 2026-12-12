//go:build linux

package main

import (
	"encoding/binary"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"
)

func canReadInputEvents() bool {
	matches, _ := filepath.Glob("/dev/input/event*")
	for _, p := range matches {
		f, err := os.Open(p)
		if err == nil {
			_ = f.Close()
			return true
		}
	}
	return false
}

func (h *hotkeyMonitor) ensureDevicesLocked() {
	if h.closed {
		return
	}
	if h.deviceScan == nil {
		h.deviceScan = make(chan struct{})
		go h.watchDevices(h.deviceScan)
	}
	paths := findInputEventDevices()
	opened := 0
	for _, p := range paths {
		if _, ok := h.openDevs[p]; ok {
			opened++
			continue
		}
		f, err := os.OpenFile(p, os.O_RDONLY|syscall.O_NONBLOCK, 0)
		if err != nil {
			continue
		}
		h.openDevs[p] = f
		opened++
		go h.readDevice(p, f)
	}
	h.accessOK = opened > 0
	h.installed = opened > 0
}

// Toshy recreates its virtual keyboard when it reloads its configuration.
func (h *hotkeyMonitor) watchDevices(stop <-chan struct{}) {
	ticker := time.NewTicker(time.Second)
	defer ticker.Stop()
	for {
		select {
		case <-stop:
			return
		case <-ticker.C:
			h.mu.Lock()
			if len(h.bindings) != 0 || h.cancelBind != nil || h.recCh != nil {
				h.ensureDevicesLocked()
			}
			h.mu.Unlock()
		}
	}
}

func (h *hotkeyMonitor) stopDevicesLocked() {
	for p, f := range h.openDevs {
		_ = f.Close()
		delete(h.openDevs, p)
	}
	h.installed = false
}

func (h *hotkeyMonitor) close() {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.closed = true
	if h.deviceScan != nil {
		close(h.deviceScan)
		h.deviceScan = nil
	}
	h.stopDevicesLocked()
	if h.recCancel != nil {
		h.recCancel()
	}
}

func findInputEventDevices() []string {
	entries, err := os.ReadDir("/sys/class/input")
	if err != nil {
		return nil
	}
	var out []string
	for _, e := range entries {
		name := e.Name()
		if !strings.HasPrefix(name, "event") {
			continue
		}
		devDir := filepath.Join("/sys/class/input", name, "device")
		devNameRaw, _ := os.ReadFile(filepath.Join(devDir, "name"))
		devName := strings.TrimSpace(string(devNameRaw))
		// Ignore our own virtual keyboard so synthetic Ctrl+V/Ctrl+C never trigger hotkeys.
		if devName == virtualKeyboardName {
			continue
		}
		evCapRaw, err := os.ReadFile(filepath.Join(devDir, "capabilities", "ev"))
		if err != nil {
			continue
		}
		evCap, err := strconv.ParseUint(strings.TrimSpace(string(evCapRaw)), 16, 64)
		if err != nil || (evCap&(1<<evKey)) == 0 {
			continue
		}
		out = append(out, filepath.Join("/dev/input", name))
	}
	return out
}

func (h *hotkeyMonitor) readDevice(path string, f *os.File) {
	defer f.Close() // release the descriptor when the keyboard disappears
	var buf [24]byte
	for {
		n, err := f.Read(buf[:])
		if err != nil || n < 24 {
			h.mu.Lock()
			if cur, ok := h.openDevs[path]; ok && cur == f {
				delete(h.openDevs, path)
				h.installed = len(h.openDevs) > 0
			}
			h.mu.Unlock()
			return
		}
		typ := binary.LittleEndian.Uint16(buf[16:18])
		code := binary.LittleEndian.Uint16(buf[18:20])
		val := int32(binary.LittleEndian.Uint32(buf[20:24]))
		if typ == evKey && (val == 0 || val == 1) {
			h.onKey(code, val == 1)
		}
	}
}
