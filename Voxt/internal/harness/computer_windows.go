package harness

import "context"

// computerHelper is DeepSeek's UI Automation helper, which dsh starts.
const computerHelper = desktopUnpacked + `\dsh-cua-windows\native\bin\win-x64\dsh-cua-windows.exe`

// ComputerHelper checks the signed helper. Windows asks for no permission
// to read or control another app of the same user, and the helper answers
// only dsh, so both of the Mac's permissions are there.
func ComputerHelper(ctx context.Context, bin string) (ComputerAccess, error) {
	if err := VerifyDesktop(ctx, bin); err != nil {
		return ComputerAccess{}, err
	}
	bundle := bin[:len(bin)-len(desktopCLI)]
	path := bundle + computerHelper
	if err := verifySigned(path); err != nil {
		return ComputerAccess{}, err
	}
	return ComputerAccess{Path: path, Accessibility: true, ScreenRecording: true}, nil
}
