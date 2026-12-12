//go:build !linux

package secrets

func linuxGet(Item) (string, error)       { return "", ErrNoKeychain }
func linuxSet(Item, string, string) error { return ErrNoKeychain }
func linuxDelete(Item) error              { return ErrNoKeychain }
