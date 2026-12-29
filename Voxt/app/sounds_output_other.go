//go:build !windows

package main

import "github.com/hehehai/actnowkit/sounds"

// platformCueOutput is nil: actnowkit's own output (the Mac's).
func platformCueOutput() sounds.Output { return nil }
