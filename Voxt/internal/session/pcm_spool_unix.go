//go:build !windows

package session

import (
	"errors"
	"os"
)

func openPCMSpool() (pcmSpool, error) {
	f, err := os.CreateTemp("", "voxt-pcm-*")
	if err != nil {
		return nil, err
	}
	// Unlink before storing audio. The open handle survives until Close,
	// including on macOS and Linux. A crash leaves no recording behind.
	if err := os.Remove(f.Name()); err != nil {
		return nil, errors.Join(err, f.Close())
	}
	return f, nil
}
