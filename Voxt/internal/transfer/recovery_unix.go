//go:build !windows

package transfer

import (
	"os"
	"syscall"
)

func userOnly(info os.FileInfo) bool {
	st, ok := info.Sys().(*syscall.Stat_t)
	return ok && st.Uid == uint32(os.Geteuid()) && info.Mode().Perm()&0077 == 0
}

func protectKey(key []byte) ([]byte, error)    { return key, nil }
func unprotectKey(data []byte) ([]byte, error) { return data, nil }
