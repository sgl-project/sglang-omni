package main

import "github.com/hehehai/actnowkit/sounds"

// platformCueOutput is Windows's own output (winsound): actnowkit's plays
// nothing off macOS.
func platformCueOutput() sounds.Output { return newPCMOutput() }
