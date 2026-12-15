//go:build !darwin

package harness

func publishDesktop(src, dest string, update bool) error { return ErrUnsupported }
