package privatefile

import (
	"os"
	"path/filepath"
	"testing"
)

func TestPrivateAfterRename(t *testing.T) {
	parent := t.TempDir()
	dir, err := TempDir(parent, "临时-")
	if err != nil {
		t.Fatal(err)
	}
	if err := Check(dir); err != nil {
		t.Fatal(err)
	}
	tmp := filepath.Join(dir, "library.db")
	if err := os.WriteFile(tmp, []byte("synthetic"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := Seal(tmp); err != nil {
		t.Fatal(err)
	}
	dst := filepath.Join(parent, "导出.voxtlibrary")
	if err := os.Rename(tmp, dst); err != nil {
		t.Fatal(err)
	}
	if err := Check(dst); err != nil {
		t.Fatal(err)
	}
	if err := Check(tmp); err == nil {
		t.Fatal("accepted a missing export")
	}
}
