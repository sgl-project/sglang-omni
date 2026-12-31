package harness

import (
	"os"
	"path/filepath"
	"testing"
)

// TestInstalledDesktop checks a real installation where there is one.
func TestInstalledDesktop(t *testing.T) {
	root := filepath.Join(os.Getenv("LOCALAPPDATA"), "Programs")
	if _, err := os.Stat(filepath.Join(root, desktopName)); err != nil {
		t.Skip("DeepSeek Harness is not installed")
	}
	bin, err := FindRuntime(root)
	if err != nil {
		t.Fatal(bin, err)
	}
	if err := VerifyDesktop(t.Context(), bin); err != nil {
		t.Fatal(err)
	}
	version, err := installedVersion(filepath.Join(root, desktopName))
	if err != nil || version != DesktopVersion {
		t.Fatalf("%q, %v", version, err)
	}
}

func TestOtherProgramsAreNotDeepSeek(t *testing.T) {
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	// Unsigned, signed only in a catalog, and signed by another company.
	for _, path := range []string{self, filepath.Join(os.Getenv("SystemRoot"), "System32", "notepad.exe"), filepath.Join(os.Getenv("SystemRoot"), "explorer.exe"), "relative.exe"} {
		if err := verifySigned(path); err != ErrDesktopInvalid {
			t.Fatal(path, err)
		}
	}
}

func TestInstalledComputerHelper(t *testing.T) {
	root := filepath.Join(os.Getenv("LOCALAPPDATA"), "Programs")
	bin, err := FindRuntime(root)
	if err != nil {
		t.Skip("DeepSeek Harness is not installed")
	}
	access, err := ComputerHelper(t.Context(), bin)
	if err != nil || !access.Accessibility || !access.ScreenRecording || filepath.Base(access.Path) != "dsh-cua-windows.exe" {
		t.Fatalf("%+v, %v", access, err)
	}
}
