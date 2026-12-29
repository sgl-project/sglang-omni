package main

import "testing"

// TestTestsUseTheInMemoryKeyring guards the TestMain hook: it runs before
// every test and before helper processes re-execute the test binary, so no
// test process can select the user's real Keychain by default.
func TestTestsUseTheInMemoryKeyring(t *testing.T) {
	if _, memory := newKeyring().(*memKeys); !memory {
		t.Fatalf("go test keyring is %T; TestMain must install memKeys before starting apps or helper processes", newKeyring())
	}
}

func TestRealKeychainIsRejectedInGoTest(t *testing.T) {
	if err := checkRealKeychain(); err == nil {
		t.Fatal("go test can still use the real macOS Keychain instead of failing before SecurityAgent opens")
	}
}
