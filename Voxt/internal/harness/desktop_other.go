//go:build !windows

package harness

import "context"

func installWindows(context.Context, string, string, func(int64, int64)) error { return ErrUnsupported }

func verifyWindowsDesktop(context.Context, string) error { return ErrDesktopInvalid }
