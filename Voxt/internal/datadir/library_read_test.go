package datadir

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
)

func TestReadLibraryConfigurationLeavesTheSourceAlone(t *testing.T) {
	cloud := t.TempDir()
	st, err := sqlitestore.Open(t.Context(), t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	file := st.Path()
	putDoc(t, st, "settings:app", `{"version":8}`)
	if err := st.Close(); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(cloud, "backup.voxtlibrary")
	if _, err := copyVerified(file, path); err != nil {
		t.Fatal(err)
	}
	if d, sum, err := ReadLibraryConfiguration(t.Context(), path); err != nil || len(sum) != 32 || len(d.Docs) == 0 {
		t.Fatal("source configuration", err)
	}
	if entries, err := os.ReadDir(cloud); err != nil || len(entries) != 1 {
		t.Fatalf("extra cloud files: %v %v", entries, err)
	}
	if err := os.WriteFile(path+"-wal", []byte("incomplete"), 0600); err != nil {
		t.Fatal(err)
	}
	if _, _, err := ReadLibraryConfiguration(t.Context(), path); err == nil {
		t.Fatal("read an incomplete export")
	}
}
