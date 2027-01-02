//go:build windows

package main

import (
	"fmt"
	"unicode/utf16"
	"unsafe"

	"golang.org/x/sys/windows"
)

// Publish all exclusions before the text, in one clipboard transaction.
// If any marker fails, never expose the temporary text without it.
func setTemporaryClipboardText(text string) error {
	if err := openClipboard(); err != nil {
		return err
	}
	defer procCloseClipboard.Call()
	if ok, _, err := procEmptyClipboard.Call(); ok == 0 {
		return fmt.Errorf("EmptyClipboard: %w", err)
	}

	var zero [4]byte // DWORD(0)
	for _, name := range []string{
		"ExcludeClipboardContentFromMonitorProcessing",
		"CanIncludeInClipboardHistory",
		"CanUploadToCloudClipboard",
	} {
		format, _, err := procRegisterClipboardFormat.Call(uintptr(unsafe.Pointer(windows.StringToUTF16Ptr(name))))
		if format == 0 {
			return fmt.Errorf("RegisterClipboardFormat(%s): %w", name, err)
		}
		if err := writePasteFormat(format, zero[:]); err != nil {
			return err
		}
	}
	encoded := append(utf16.Encode([]rune(text)), 0)
	return writePasteFormat(clipboardUnicodeText, unsafe.Slice((*byte)(unsafe.Pointer(&encoded[0])), len(encoded)*2))
}

func writePasteFormat(format uintptr, data []byte) error {
	size := uintptr(len(data))
	memory, _, err := procGlobalAlloc.Call(globalMoveable, size)
	if memory == 0 {
		return fmt.Errorf("GlobalAlloc: %w", err)
	}
	destination, _, err := procGlobalLock.Call(memory)
	if destination == 0 {
		procGlobalFree.Call(memory)
		return fmt.Errorf("GlobalLock: %w", err)
	}
	procRtlMoveMemory.Call(destination, uintptr(unsafe.Pointer(&data[0])), size)
	procGlobalUnlock.Call(memory)
	if ok, _, err := procSetClipboardData.Call(format, memory); ok == 0 {
		procGlobalFree.Call(memory)
		return fmt.Errorf("SetClipboardData(%d): %w", format, err)
	}
	return nil
}
