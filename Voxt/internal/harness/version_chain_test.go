package harness

import (
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/foldersnap"
)

// Each card has a separate archive and undo. File creation may have a
// stricter umask than the file in the archive.
func TestVersionChain(t *testing.T) {
	for _, kind := range []string{"ordinary", "group writable", "manual content", "manual mode"} {
		t.Run(kind, func(t *testing.T) {
			dir := t.TempDir()
			file := filepath.Join(dir, "a.txt")
			mode := os.FileMode(0644)
			if kind == "group writable" {
				mode = 0664
			}
			must := func(e error) {
				t.Helper()
				if e != nil {
					t.Fatal(e)
				}
			}
			read := func(path string) string { t.Helper(); b, e := os.ReadFile(path); must(e); return string(b) }
			look := func() foldersnap.Folder { f, e := foldersnap.Look(dir, 100); must(e); return f }
			values := []string{"v0", "V1", "V2", "V3"}
			must(os.WriteFile(file, []byte(values[0]), 0600))
			must(os.Chmod(file, mode))
			if info, e := os.Stat(file); e == nil {
				mode = info.Mode().Perm() // as the system keeps it: Windows has no group bits
			}
			var cards []foldersnap.Undo
			for i := 1; i < len(values); i++ {
				s := fake(t, func(c *Config) { c.Dir = dir })
				before := look()
				must(s.SayWithBackup("version a.txt", "", t.TempDir(), ""))
				snap := until(t, s, "backup", rested)
				s.Close()
				versions, e := VersionDir(s.cfg.Home, snap.ID)
				must(e)
				paths, e := filepath.Glob(filepath.Join(versions, "*", "a.txt"))
				must(e)
				if len(paths) != 1 || read(paths[0]) != values[i-1] {
					t.Fatal("missing original", i)
				}
				must(os.WriteFile(file, []byte(values[i]), 0600))
				stamp := time.Unix(1700000000+int64(i), 0)
				must(os.Chtimes(file, stamp, stamp))
				choices := foldersnap.UndoFiles(dir, snap.Backup, before, look())
				if len(choices) != 1 {
					t.Fatal("unexpected choices", len(choices))
				}
				cards = append(cards, choices[0])
				t.Logf("turn=%d original=%s disk=%s", i, read(paths[0]), read(file))
			}
			if kind == "manual content" || kind == "manual mode" {
				want := "V3"
				if kind == "manual mode" {
					must(os.Chmod(file, otherMode))
					t.Cleanup(func() { _ = os.Chmod(file, 0600) })
				} else {
					want = "XX"
					must(os.WriteFile(file, []byte(want), 0600))
					stamp := time.Unix(1700000003, 0)
					must(os.Chtimes(file, stamp, stamp))
				}
				saved, e := cards[2].Apply(dir)
				if !errors.Is(e, foldersnap.ErrChanged) || saved != "" || read(file) != want {
					t.Fatal("manual change lost")
				}
				if _, e = os.Stat(filepath.Join(dir, ".trash")); !errors.Is(e, os.ErrNotExist) {
					t.Fatal("unexpected trash")
				}
				t.Logf("refused=true disk=%s trash=absent", read(file))
				return
			}
			for i := len(cards); i > 0; i-- {
				saved, e := cards[i-1].Apply(dir)
				must(e)
				info, e := os.Stat(file)
				must(e)
				displaced := read(filepath.Join(dir, saved))
				t.Logf("undo=%d disk=%s displaced=%s mode=%#o", i, read(file), displaced, info.Mode().Perm())
				if displaced != values[i] || read(file) != values[i-1] || info.Mode().Perm() != mode {
					t.Errorf("expected %s with permissions %#o", values[i-1], mode)
				}
			}
		})
	}
}
