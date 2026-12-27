//go:build windows

package main

import (
	"fmt"
	"time"
	"unicode/utf16"
	"unsafe"

	"golang.org/x/sys/windows"
)

const (
	clipboardBitmap           = 2
	clipboardMetafile         = 3
	clipboardPalette          = 9
	clipboardUnicodeText      = 13
	clipboardEnhancedMetafile = 14
	clipboardOwnerDisplay     = 0x0080
	clipboardRegistered       = 0xc000
	clipboardReadLimit        = 200 * time.Millisecond
	globalMoveable            = 0x0002
)

var (
	kernel32                       = windows.NewLazySystemDLL("kernel32.dll")
	procCloseClipboard             = user32.NewProc("CloseClipboard")
	procEnumClipboardFormats       = user32.NewProc("EnumClipboardFormats")
	procEmptyClipboard             = user32.NewProc("EmptyClipboard")
	procGetClipboardData           = user32.NewProc("GetClipboardData")
	procGetClipboardSequence       = user32.NewProc("GetClipboardSequenceNumber")
	procGlobalAlloc                = kernel32.NewProc("GlobalAlloc")
	procGlobalFree                 = kernel32.NewProc("GlobalFree")
	procGlobalLock                 = kernel32.NewProc("GlobalLock")
	procGlobalSize                 = kernel32.NewProc("GlobalSize")
	procGlobalUnlock               = kernel32.NewProc("GlobalUnlock")
	procIsClipboardFormatAvailable = user32.NewProc("IsClipboardFormatAvailable")
	procOpenClipboard              = user32.NewProc("OpenClipboard")
	procRtlMoveMemory              = kernel32.NewProc("RtlMoveMemory")
	procSetClipboardData           = user32.NewProc("SetClipboardData")
)

// clipboardSnapshot holds a copy of what is on the clipboard, as the clipboard drops its data once it has other text.
type clipboardSnapshot struct {
	formats     []clipboardFormat
	unreadable  bool // it had something, and none of it could be read
	ourSequence uint32
}

type clipboardFormat struct {
	number uintptr
	data   []byte
}

func snapshotClipboard() (*clipboardSnapshot, error) {
	// OLE keeps the window and the object of the program that copied in these two.
	ole := map[uintptr]bool{}
	for _, name := range []string{"DataObject", "Ole Private Data"} {
		number, _, _ := procRegisterClipboardFormat.Call(uintptr(unsafe.Pointer(windows.StringToUTF16Ptr(name))))
		ole[number] = true
	}
	if err := openClipboard(); err != nil {
		return nil, err
	}
	defer procCloseClipboard.Call()
	snapshot := &clipboardSnapshot{}
	// Note (Jiaxin Deng): a program may make each format only when asked, so a large table must not hold up the paste.
	deadline := time.Now().Add(clipboardReadLimit)
	number, _, _ := procEnumClipboardFormats.Call(0)
	snapshot.unreadable = number != 0
	for ; number != 0; number, _, _ = procEnumClipboardFormats.Call(number) {
		if ole[number] || !isMemoryFormat(number) || number != clipboardUnicodeText && time.Now().After(deadline) {
			continue
		}
		data, err := clipboardBytes(number)
		if err != nil && number == clipboardUnicodeText {
			return nil, err
		} else if len(data) > 0 {
			snapshot.formats = append(snapshot.formats, clipboardFormat{number, data})
			snapshot.unreadable = false
		}
	}
	return snapshot, nil
}

// isMemoryFormat is false for formats that hold a drawing handle or belong to their owner's window. Windows makes a
// bitmap again from the DIB beside it.
func isMemoryFormat(number uintptr) bool {
	switch number {
	case clipboardBitmap, clipboardMetafile, clipboardPalette, clipboardEnhancedMetafile:
		return false
	}
	return number < clipboardOwnerDisplay || number >= clipboardRegistered
}

func snapshotAndSetClipboard(text string, preserve bool) (*clipboardSnapshot, error) {
	snapshot := &clipboardSnapshot{}
	if preserve {
		var err error
		snapshot, err = snapshotClipboard()
		if err != nil {
			return nil, err
		}
	}
	if err := setClipboardText(text); err != nil {
		if preserve {
			_ = snapshot.writeBack()
		}
		return nil, err
	}
	sequence, _, _ := procGetClipboardSequence.Call()
	snapshot.ourSequence = uint32(sequence)
	return snapshot, nil
}

func setClipboardText(text string) error {
	encoded := append(utf16.Encode([]rune(text)), 0)
	data := unsafe.Slice((*byte)(unsafe.Pointer(&encoded[0])), len(encoded)*2)
	return writeClipboard([]clipboardFormat{{clipboardUnicodeText, data}})
}

func writeClipboard(formats []clipboardFormat) error {
	if err := openClipboard(); err != nil {
		return err
	}
	defer procCloseClipboard.Call()
	return replaceClipboard(formats)
}

// replaceClipboard needs the clipboard open.
func replaceClipboard(formats []clipboardFormat) error {
	result, _, callErr := procEmptyClipboard.Call()
	if result == 0 {
		return fmt.Errorf("EmptyClipboard: %w", callErr)
	}
	var failed error
	for _, format := range formats {
		if err := addToClipboard(format); err != nil && failed == nil {
			failed = err
		}
	}
	return failed
}

func addToClipboard(format clipboardFormat) error {
	memory, _, callErr := procGlobalAlloc.Call(globalMoveable, uintptr(len(format.data)))
	if memory == 0 {
		return fmt.Errorf("GlobalAlloc: %w", callErr)
	}
	destination, _, callErr := procGlobalLock.Call(memory)
	if destination == 0 {
		procGlobalFree.Call(memory)
		return fmt.Errorf("GlobalLock: %w", callErr)
	}
	procRtlMoveMemory.Call(destination, uintptr(unsafe.Pointer(&format.data[0])), uintptr(len(format.data)))
	procGlobalUnlock.Call(memory)
	result, _, callErr := procSetClipboardData.Call(format.number, memory)
	if result == 0 {
		procGlobalFree.Call(memory)
		return fmt.Errorf("SetClipboardData(%d): %w", format.number, callErr)
	}
	return nil
}

func openClipboard() error {
	for attempt := 0; attempt < 25; attempt++ {
		result, _, _ := procOpenClipboard.Call(0)
		if result != 0 {
			return nil
		}
		waitForClipboardMessage()
	}
	return fmt.Errorf("OpenClipboard failed after 250 ms")
}

func clipboardText() (string, error) {
	if err := openClipboard(); err != nil {
		return "", err
	}
	defer procCloseClipboard.Call()
	memory, _, callErr := procGetClipboardData.Call(clipboardUnicodeText)
	if memory == 0 {
		return "", fmt.Errorf("GetClipboardData(CF_UNICODETEXT): %w", callErr)
	}
	address, _, callErr := procGlobalLock.Call(memory)
	if address == 0 {
		return "", fmt.Errorf("GlobalLock: %w", callErr)
	}
	byteCount, _, _ := procGlobalSize.Call(memory)
	if byteCount < 2 {
		procGlobalUnlock.Call(memory)
		return "", nil
	}
	encoded := make([]uint16, byteCount/2)
	procRtlMoveMemory.Call(uintptr(unsafe.Pointer(&encoded[0])), address, byteCount)
	procGlobalUnlock.Call(memory)
	return windows.UTF16ToString(encoded), nil
}

func (snapshot *clipboardSnapshot) writeBack() error {
	return writeClipboard(snapshot.formats)
}

func (snapshot *clipboardSnapshot) restore() (restored bool, taken bool, err error) {
	if snapshot == nil {
		return false, false, nil
	}
	if snapshot.unreadable {
		return false, false, fmt.Errorf("nothing of the clipboard could be read before the paste")
	}
	if err := openClipboard(); err != nil {
		return false, false, err
	}
	defer procCloseClipboard.Call()
	// Note (Jiaxin Deng): compared with the clipboard open, as the user can copy while openClipboard waits for it.
	sequence, _, _ := procGetClipboardSequence.Call()
	if uint32(sequence) != snapshot.ourSequence {
		return false, true, nil
	}
	if err := replaceClipboard(snapshot.formats); err != nil {
		return false, false, err
	}
	return true, false, nil
}
