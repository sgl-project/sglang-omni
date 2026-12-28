package main

import (
	"errors"
	"testing"
)

var errRealKeychainInTest = errors.New("go test must use the in-memory memKeys keyring, not the real macOS Keychain")

// checkRealKeychain keeps a test that bypasses TestMain's keyring hook from
// opening the user's Keychain (and its SecurityAgent dialogs). It is a no-op
// in the production app, including helper processes it launches.
func checkRealKeychain() error {
	if testing.Testing() {
		return errRealKeychainInTest
	}
	return nil
}
