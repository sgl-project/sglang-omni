//go:build windows

package main

import (
	"bytes"
	"crypto/rand"
	"errors"
	"fmt"
	"runtime"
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
	release, err := openClipboard()
	if err != nil {
		return nil, err
	}
	defer release()
	return snapshotOpenClipboard()
}

func snapshotOpenClipboard() (*clipboardSnapshot, error) {
	// OLE keeps the window and the object of the program that copied in these two.
	ole := map[uintptr]bool{}
	for _, name := range []string{"DataObject", "Ole Private Data"} {
		number, _, _ := procRegisterClipboardFormat.Call(uintptr(unsafe.Pointer(windows.StringToUTF16Ptr(name))))
		ole[number] = true
	}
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
	if snapshot.unreadable {
		return nil, fmt.Errorf("cannot preserve the current clipboard formats")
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
	if !preserve {
		return &clipboardSnapshot{}, setClipboardText(text)
	}
	// Keep the clipboard open across snapshot, privacy markers and write.
	release, err := openClipboard()
	if err != nil {
		return nil, err
	}
	prior, _, _ := procGetClipboardSequence.Call()
	if prior == 0 {
		release()
		return nil, fmt.Errorf("clipboard sequence unavailable")
	}
	snapshot, err := snapshotOpenClipboard()
	if err != nil {
		release()
		return nil, err
	}
	// Windows may synthesize extra formats when CloseClipboard runs. A
	// sequence taken before that close would reject our own restoration.
	// Verify a per-paste marker after reopening, in case a new user copy
	// won the intervening race (even if it contains exactly the same text).
	var token [16]byte
	rand.Read(token[:])
	format, _, callErr := procRegisterClipboardFormat.Call(uintptr(unsafe.Pointer(windows.StringToUTF16Ptr("Voxt.TransientPaste"))))
	if format == 0 {
		release()
		return nil, fmt.Errorf("RegisterClipboardFormat: %w", callErr)
	}
	if current, _, _ := procGetClipboardSequence.Call(); current != prior {
		release()
		return nil, fmt.Errorf("clipboard changed during backup")
	}
	if err = setTemporaryClipboardText(text); err == nil {
		err = addToClipboard(clipboardFormat{format, token[:]})
	}
	if err != nil {
		restoreErr := replaceClipboard(snapshot.formats)
		release()
		return nil, errors.Join(err, restoreErr)
	}
	release()
	release, err = openClipboard()
	if err != nil {
		return nil, err
	}
	defer release()
	marker, err := clipboardBytes(format)
	if err != nil || !bytes.HasPrefix(marker, token[:]) {
		return nil, fmt.Errorf("clipboard changed before paste")
	}
	sequence, _, _ := procGetClipboardSequence.Call()
	if sequence == 0 {
		return nil, errors.Join(fmt.Errorf("clipboard sequence unavailable"), replaceClipboard(snapshot.formats))
	}
	snapshot.ourSequence = uint32(sequence)
	return snapshot, nil
}

func setClipboardText(text string) error {
	encoded := append(utf16.Encode([]rune(text)), 0)
	data := unsafe.Slice((*byte)(unsafe.Pointer(&encoded[0])), len(encoded)*2)
	return writeClipboard([]clipboardFormat{{clipboardUnicodeText, data}})
}

func writeClipboard(formats []clipboardFormat) error {
	release, err := openClipboard()
	if err != nil {
		return err
	}
	defer release()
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

// Keep a private message-only window alive across EmptyClipboard, each
// SetClipboardData and CloseClipboard. The opener and owner must belong
// to this OS thread, even if Go reschedules the caller while waiting.
func openClipboard() (func(), error) {
	return withClipboardOwner(func(owner uintptr) bool {
		result, _, _ := procOpenClipboard.Call(owner)
		return result != 0
	}, func() { procCloseClipboard.Call() })
}

func withClipboardOwner(open func(uintptr) bool, closeBoard func()) (func(), error) {
	runtime.LockOSThread()
	const messageOnly = ^uintptr(2) // HWND_MESSAGE
	owner, _, err := user32.NewProc("CreateWindowExW").Call(0,
		uintptr(unsafe.Pointer(windows.StringToUTF16Ptr("STATIC"))),
		0, 0, 0, 0, 0, 0, messageOnly, 0, 0, 0)
	if owner == 0 {
		runtime.UnlockOSThread()
		return nil, fmt.Errorf("create clipboard owner: %w", err)
	}
	destroy := func() {
		user32.NewProc("DestroyWindow").Call(owner)
		runtime.UnlockOSThread()
	}
	thread, _, _ := user32.NewProc("GetWindowThreadProcessId").Call(owner, 0)
	if thread != uintptr(windows.GetCurrentThreadId()) {
		destroy()
		return nil, fmt.Errorf("invalid clipboard owner")
	}
	for attempt := 0; attempt < 25; attempt++ {
		if open(owner) {
			return func() {
				closeBoard()
				destroy()
			}, nil
		}
		waitForClipboardMessage()
	}
	destroy()
	return nil, fmt.Errorf("OpenClipboard failed after 250 ms")
}

func clipboardText() (string, error) {
	release, err := openClipboard()
	if err != nil {
		return "", err
	}
	defer release()
	memory, _, callErr := procGetClipboardData.Call(clipboardUnicodeText)
	if memory == 0 {
		return "", fmt.Errorf("GetClipboardData(CF_UNICODETEXT): %w", callErr)
	}
	address, _, callErr := procGlobalLock.Call(memory)
	if address == 0 {
		return "", fmt.Errorf("GlobalLock: %w", callErr)
	}
	byteCount, _, _ := procGlobalSize.Call(memory)
	if byteCount < 2 || byteCount%2 != 0 {
		procGlobalUnlock.Call(memory)
		return "", nil
	}
	encoded := make([]uint16, byteCount/2)
	procRtlMoveMemory.Call(uintptr(unsafe.Pointer(&encoded[0])), address, byteCount)
	procGlobalUnlock.Call(memory)
	return windows.UTF16ToString(encoded), nil
}

func (snapshot *clipboardSnapshot) restore() (restored bool, taken bool, err error) {
	if snapshot == nil {
		return false, false, nil
	}
	if snapshot.unreadable {
		return false, false, fmt.Errorf("nothing of the clipboard could be read before the paste")
	}
	release, err := openClipboard()
	if err != nil {
		return false, false, err
	}
	defer release()
	// Note (Jiaxin Deng): compared with the clipboard open, as the user can copy while openClipboard waits for it.
	sequence, _, _ := procGetClipboardSequence.Call()
	if sequence == 0 || uint32(sequence) != snapshot.ourSequence {
		return false, true, nil
	}
	if err := replaceClipboard(snapshot.formats); err != nil {
		return false, false, err
	}
	return true, false, nil
}
