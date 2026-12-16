//go:build darwin

package datadir

import (
	"bytes"
	"context"
	"fmt"
	"os/exec"
)

// sqlite3 is macOS's: its .backup copies a consistent snapshot while the
// app keeps writing (the sqlite plugin refuses VACUUM INTO).
var sqlite3 = "/usr/bin/sqlite3"

func backupDB(ctx context.Context, src, snap string) error {
	out, err := exec.CommandContext(ctx, sqlite3, src, ".backup '"+snap+"'").CombinedOutput()
	if err != nil {
		return fmt.Errorf("copying the library: %v: %s", err, bytes.TrimSpace(out))
	}
	return nil
}
