package transfer

import (
	"bytes"
	"os"
	"unsafe"

	"golang.org/x/sys/windows"
)

// Unix permission bits are not available. DPAPI binds the stored bytes to
// the current Windows user. No interactive prompt or machine-wide access.
func userOnly(os.FileInfo) bool { return true }

func protectKey(key []byte) ([]byte, error)    { return dpapi(key, true) }
func unprotectKey(data []byte) ([]byte, error) { return dpapi(data, false) }

func dpapi(data []byte, protect bool) ([]byte, error) {
	if len(data) == 0 {
		return nil, ErrRecoveryKey
	}
	in := windows.DataBlob{Size: uint32(len(data)), Data: &data[0]}
	var out windows.DataBlob
	var err error
	if protect {
		err = windows.CryptProtectData(&in, nil, nil, 0, nil, windows.CRYPTPROTECT_UI_FORBIDDEN, &out)
	} else {
		err = windows.CryptUnprotectData(&in, nil, nil, 0, nil, windows.CRYPTPROTECT_UI_FORBIDDEN, &out)
	}
	if err != nil {
		return nil, err
	}
	defer windows.LocalFree(windows.Handle(uintptr(unsafe.Pointer(out.Data))))
	b := unsafe.Slice(out.Data, out.Size)
	defer clear(b)
	return bytes.Clone(b), nil
}
