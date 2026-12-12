//go:build linux

package main

import (
	"encoding/binary"
	"fmt"
	"os"
	"sync"
	"syscall"
	"time"
	"unsafe"
)

// Linux uinput ioctl constants (x86_64/arm64).
const (
	uiDevCreate  = 0x5501
	uiDevDestroy = 0x5502
	uiDevSetup   = 0x405c5503
	uiSetEvBit   = 0x40045564
	uiSetKeyBit  = 0x40045565

	busVirtual = 0x06
	synReport  = 0
)

const virtualKeyboardName = "voxtnew-virtual-keyboard"

type inputID struct {
	BusType uint16
	Vendor  uint16
	Product uint16
	Version uint16
}

type uinputSetup struct {
	ID           inputID
	Name         [80]byte
	FFEffectsMax uint32
}

type inputEvent struct {
	Sec   int64
	Usec  int64
	Type  uint16
	Code  uint16
	Value int32
}

type virtualKeyboard struct {
	mu  sync.Mutex
	f   *os.File
	err error
}

func newVirtualKeyboard() *virtualKeyboard {
	return &virtualKeyboard{}
}

func (vk *virtualKeyboard) ensureLocked() error {
	if vk.f != nil {
		return nil
	}
	f, err := os.OpenFile("/dev/uinput", os.O_WRONLY|syscall.O_NONBLOCK, 0)
	if err != nil {
		vk.err = err
		return err
	}
	ioctl := func(req uintptr, arg uintptr) error {
		_, _, errno := syscall.Syscall(syscall.SYS_IOCTL, f.Fd(), req, arg)
		if errno != 0 {
			return errno
		}
		return nil
	}
	if err := ioctl(uiSetEvBit, evKey); err != nil {
		_ = f.Close()
		return fmt.Errorf("UI_SET_EVBIT(EV_KEY): %w", err)
	}
	if err := ioctl(uiSetEvBit, evSyn); err != nil {
		_ = f.Close()
		return fmt.Errorf("UI_SET_EVBIT(EV_SYN): %w", err)
	}
	// Register bits 1..31 (KEY_ESC..KEY_S) so udev/libinput sets ID_INPUT_KEYBOARD=1
	// and Wayland/Mutter accepts synthetic keystrokes, plus paste/copy/navigation keys.
	// Deliberately omit KEY_Z (44) so keyboard remappers like xwaykeyz/toshy (which
	// require A_Z_SPACE including KEY_Z) do not grab and remap Ctrl+V to Super+V.
	for code := uintptr(1); code <= 31; code++ {
		_ = ioctl(uiSetKeyBit, code)
	}
	extraKeys := []uintptr{
		keyLeftShift, keyLeftAlt, keyRightCtrl, keyLeftMeta,
		keyC, keyV,
		keySpace, keyDelete,
		keyUp, keyDown, keyLeft, keyRight,
		keyHome, keyEnd, keyPageUp, keyPageDown,
	}
	for _, code := range extraKeys {
		_ = ioctl(uiSetKeyBit, code)
	}
	var setup uinputSetup
	setup.ID = inputID{BusType: busVirtual, Vendor: 0x564f, Product: 0x5854, Version: 1}
	copy(setup.Name[:], virtualKeyboardName)
	if err := ioctl(uiDevSetup, uintptr(unsafe.Pointer(&setup))); err != nil {
		_ = f.Close()
		return fmt.Errorf("UI_DEV_SETUP: %w", err)
	}
	if err := ioctl(uiDevCreate, 0); err != nil {
		_ = f.Close()
		return fmt.Errorf("UI_DEV_CREATE: %w", err)
	}
	// Give libinput / compositor a moment to register the virtual keyboard.
	time.Sleep(120 * time.Millisecond)
	vk.f = f
	vk.err = nil
	return nil
}

func (vk *virtualKeyboard) emitLocked(typ, code uint16, val int32) error {
	now := time.Now()
	ev := inputEvent{
		Sec:   now.Unix(),
		Usec:  int64(now.Nanosecond() / 1000),
		Type:  typ,
		Code:  code,
		Value: val,
	}
	var buf [24]byte
	binary.LittleEndian.PutUint64(buf[0:8], uint64(ev.Sec))
	binary.LittleEndian.PutUint64(buf[8:16], uint64(ev.Usec))
	binary.LittleEndian.PutUint16(buf[16:18], ev.Type)
	binary.LittleEndian.PutUint16(buf[18:20], ev.Code)
	binary.LittleEndian.PutUint32(buf[20:24], uint32(ev.Value))
	_, err := vk.f.Write(buf[:])
	return err
}

func (vk *virtualKeyboard) synLocked() error {
	return vk.emitLocked(evSyn, synReport, 0)
}

func (vk *virtualKeyboard) sendCombo(mods []uint16, key uint16) error {
	vk.mu.Lock()
	defer vk.mu.Unlock()
	if err := vk.ensureLocked(); err != nil {
		return err
	}
	for _, m := range mods {
		if err := vk.emitLocked(evKey, m, 1); err != nil {
			return err
		}
		_ = vk.synLocked()
	}
	if len(mods) > 0 {
		time.Sleep(15 * time.Millisecond)
	}
	if err := vk.emitLocked(evKey, key, 1); err != nil {
		return err
	}
	_ = vk.synLocked()
	time.Sleep(25 * time.Millisecond)
	if err := vk.emitLocked(evKey, key, 0); err != nil {
		return err
	}
	_ = vk.synLocked()
	time.Sleep(15 * time.Millisecond)
	for i := len(mods) - 1; i >= 0; i-- {
		_ = vk.emitLocked(evKey, mods[i], 0)
		_ = vk.synLocked()
	}
	return nil
}

func (vk *virtualKeyboard) close() {
	vk.mu.Lock()
	defer vk.mu.Unlock()
	if vk.f != nil {
		_, _, _ = syscall.Syscall(syscall.SYS_IOCTL, vk.f.Fd(), uiDevDestroy, 0)
		_ = vk.f.Close()
		vk.f = nil
	}
}
