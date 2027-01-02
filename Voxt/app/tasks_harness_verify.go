package main

import (
	"context"
	"os"
	"path/filepath"
	"sync"
)

// harnessChecks keeps what codesign last said of a bundle, by the CLI's path
// and the time its Info.plist changed: one check takes over a second, and the
// task page looks the Harness up every few seconds. It only picks which copy
// to use; each launch still checks the signature.
var harnessChecks sync.Map

type harnessCheck struct {
	bin     string
	changed int64
}

func harnessCheckOf(bin string) harnessCheck {
	key := harnessCheck{bin: bin}
	// bin is Contents/Resources/... in the bundle.
	for dir := filepath.Dir(bin); dir != filepath.Dir(dir); dir = filepath.Dir(dir) {
		if filepath.Base(dir) == "Contents" {
			if st, err := os.Stat(filepath.Join(dir, "Info.plist")); err == nil {
				key.changed = st.ModTime().UnixNano()
			}
			break
		}
	}
	return key
}

// checkHarness verifies bin now and keeps the answer.
func checkHarness(ctx context.Context, bin string) error {
	key := harnessCheckOf(bin)
	err := verifyHarness(ctx, bin)
	if ctx.Err() == nil {
		harnessChecks.Store(key, err)
	}
	return err
}

// checkedHarness is the kept answer for bin, or a check if it has none.
func checkedHarness(bin string) error {
	if kept, ok := harnessChecks.Load(harnessCheckOf(bin)); ok {
		err, _ := kept.(error)
		return err
	}
	return checkHarness(context.Background(), bin)
}
