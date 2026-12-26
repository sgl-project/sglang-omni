//go:build windows

package session

import (
	"crypto/rand"
	"encoding/hex"
	"errors"
	"os"
	"path/filepath"

	"golang.org/x/sys/windows"
)

// openPCMSpool creates an exclusive temporary spool file marked
// FILE_FLAG_DELETE_ON_CLOSE so Windows deletes it when the handle
// closes, including on a crash (Windows rejects unlinking open files).
func openPCMSpool() (pcmSpool, error) {
	dir := os.TempDir()
	var raw [16]byte
	for range 16 {
		if _, err := rand.Read(raw[:]); err != nil {
			return nil, err
		}
		path := filepath.Join(dir, "voxt-pcm-"+hex.EncodeToString(raw[:]))
		namep, err := windows.UTF16PtrFromString(path)
		if err != nil {
			return nil, err
		}
		h, err := windows.CreateFile(
			namep,
			windows.GENERIC_READ|windows.GENERIC_WRITE,
			0,
			nil,
			windows.CREATE_NEW,
			windows.FILE_ATTRIBUTE_TEMPORARY|windows.FILE_FLAG_DELETE_ON_CLOSE,
			0,
		)
		if err == nil {
			return os.NewFile(uintptr(h), path), nil
		}
		if !errors.Is(err, windows.ERROR_FILE_EXISTS) {
			return nil, &os.PathError{Op: "open", Path: path, Err: err}
		}
	}
	return nil, os.ErrExist
}
