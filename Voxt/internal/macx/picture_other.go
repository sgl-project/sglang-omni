//go:build !darwin

package macx

import (
	"errors"
	"fmt"
)

// PasteboardPicture has nothing to read: the pasteboard is macOS's.
func PasteboardPicture() []byte { return nil }

// PictureJPEG reports that only macOS reads the formats Go does not.
func PictureJPEG([]byte, float64) ([]byte, error) {
	return nil, fmt.Errorf("macx: this picture format requires macOS: %w", errors.ErrUnsupported)
}
