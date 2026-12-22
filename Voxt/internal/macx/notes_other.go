//go:build !darwin

package macx

func ShareNote(string) bool { return false }
