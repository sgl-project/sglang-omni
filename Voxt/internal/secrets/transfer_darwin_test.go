package secrets

import (
	"os"
	"os/exec"
	"path/filepath"
	"testing"
)

func TestTransferIsolatedKeychain(t *testing.T) {
	if os.Getenv("VOXT_SYNC_TEST_CREDENTIALS") != "1" {
		t.Skip("requires a temporary macOS keychain")
	}
	file := filepath.Join(t.TempDir(), "isolated.keychain-db")
	run := func(args ...string) {
		t.Helper()
		if err := exec.Command("/usr/bin/security", args...).Run(); err != nil {
			t.Fatal(args[0], err)
		}
	}
	run("create-keychain", "-p", "local-test-only", file)
	defer run("delete-keychain", file)
	run("unlock-keychain", "-p", "local-test-only", file)
	k := Item{Service: "VoxtSyncTests", Account: "synthetic", File: file}
	if !k.Vacant() {
		t.Fatal("empty account")
	}
	if err := k.Set("SGVsbG8tU3luYy1UZXN0"); err != nil {
		t.Fatal(err)
	}
	if v, err := k.Get(); err != nil || v != "SGVsbG8tU3luYy1UZXN0" || k.Vacant() {
		t.Fatal("stored value", err)
	}
	if err := k.Delete(); err != nil || !k.Vacant() {
		t.Fatal("deleted value", err)
	}
}
