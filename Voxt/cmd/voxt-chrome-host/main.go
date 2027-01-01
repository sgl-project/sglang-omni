//go:build darwin || linux

// Command voxt-chrome-host is the Native Messaging endpoint for the
// separately installed, user-approved Voxt extension.
package main

import (
	"os"

	"github.com/sgl-project/sglang-omni/Voxt/internal/chromebridge"
)

// The per-user installer pins the ID of its one allowed extension.
var extensionID string

func main() {
	if chromebridge.Run(extensionID, os.Args[1:], os.Stdin, os.Stdout) != nil {
		os.Exit(1)
	}
}
