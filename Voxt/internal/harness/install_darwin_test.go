package harness

import (
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness/fakedsh"
)

func TestDesktopInUse(t *testing.T) {
	bundle, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	bin := filepath.Join(bundle, "Contents", "MacOS", "DeepSeek Harness")
	if err := os.MkdirAll(filepath.Dir(bin), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := exec.Command("/bin/cp", os.Args[0], bin).Run(); err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command(bin)
	cmd.Env = append(os.Environ(), fakedsh.Env+"=served")
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	err = checkIdle(t.Context(), bundle)
	_ = cmd.Process.Kill()
	_ = cmd.Wait()
	if !errors.Is(err, ErrInUse) {
		t.Fatalf("did not detect running app: %v", err)
	}
	if err := checkIdle(t.Context(), bundle); err != nil {
		t.Fatal(err)
	}
}

func TestPublishDesktop(t *testing.T) {
	dir := t.TempDir()
	src, dest := filepath.Join(dir, "new"), filepath.Join(dir, desktopName)
	for _, d := range []string{src, dest} {
		if err := os.Mkdir(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	before, _ := os.Stat(dest)
	if err := publishDesktop(src, dest, false); err == nil {
		t.Fatal("install overwrote existing app")
	}
	if err := publishDesktop(src, dest, true); err != nil {
		t.Fatal(err)
	}
	after, err := os.Stat(src)
	if err != nil || !os.SameFile(before, after) {
		t.Fatal("old bundle was not preserved by swap")
	}
}
