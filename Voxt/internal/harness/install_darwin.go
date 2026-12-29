package harness

import (
	"errors"

	"github.com/ebitengine/purego"
)

// Keep the old bundle in staging until the complete new one is in place.
func publishDesktop(src, dest string, update bool) error {
	const (
		renameSwap = 0x2
		renameExcl = 0x4
	)
	flags := uint32(renameExcl)
	if update {
		flags = renameSwap
	}
	var rename func(string, string, uint32) int32
	purego.RegisterLibFunc(&rename, purego.RTLD_DEFAULT, "renamex_np")
	if rename(src, dest, flags) != 0 {
		return errors.New("could not move DeepSeek Harness into Applications")
	}
	return nil
}
