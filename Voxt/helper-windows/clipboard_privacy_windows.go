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
		if err := addToClipboard(clipboardFormat{format, zero[:]}); err != nil {
			return err
		}
	}
	encoded := append(utf16.Encode([]rune(text)), 0)
	return addToClipboard(clipboardFormat{clipboardUnicodeText, unsafe.Slice((*byte)(unsafe.Pointer(&encoded[0])), len(encoded)*2)})
}
