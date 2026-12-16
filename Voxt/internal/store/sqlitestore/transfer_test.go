package sqlitestore

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/egoist/mygo/plugins/sqlite"
)

func TestTransferBatchAndBackup(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	st := openTest(t, dir)
	defer st.Close()
	const key = "settings:app"
	put := func(data string) {
		t.Helper()
		if err := st.Documents().Put(ctx, key, []byte(data)); err != nil {
			t.Fatal(err)
		}
	}
	read := func(file string) TransferData {
		t.Helper()
		d, e := ReadTransfer(ctx, file)
		if e != nil {
			t.Fatal(e)
		}
		return d
	}
	put(`{"version":8}`)
	before := read(st.Path())
	next := before.Clone()
	next.Docs[key] = `{"version":8,"features":{"rewrite":{"prompt":"one"}}}`
	next.Terms = []TransferTerm{{Profile: "default", ID: "a", Term: "Apple", Aliases: []string{"苹果"}, Enabled: true}}
	if err := ApplyTransfer(ctx, st.Path(), before, next); err != nil {
		t.Fatal(err)
	}
	after := read(st.Path())
	if len(after.Terms) != 1 || after.Terms[0].Aliases[0] != "苹果" || after.Docs[key] != next.Docs[key] {
		t.Fatal(after)
	}
	if err := ApplyTransfer(ctx, st.Path(), before, next); !errors.Is(err, ErrChanged) {
		t.Fatalf("stale preview: %v", err)
	}
	bad := after.Clone()
	bad.Docs[key] = `{"version":8}`
	bad.Terms = append(bad.Terms, TransferTerm{Profile: "default", ID: "b", Term: "APPLE"})
	if err := ApplyTransfer(ctx, st.Path(), after, bad); err == nil {
		t.Fatal("duplicate accepted")
	}
	if read(st.Path()).raw != after.raw {
		t.Fatal("partial write")
	}
	// Checkpoint the old value, then add a new commit to the WAL.
	pin, err := sqlite.Open(ctx, st.Path(), sqlite.OpenOptions{})
	if err != nil {
		t.Fatal(err)
	}
	defer pin.Close()
	if _, err := pin.Query(ctx, "PRAGMA wal_checkpoint(TRUNCATE)"); err != nil {
		t.Fatal(err)
	}
	put(`{"version":8,"general":{"mainLanguage":"zh"}}`)
	file := filepath.Join(t.TempDir(), "it's a snapshot.voxtlibrary")
	if err := BackupFile(ctx, st.Path(), file); err != nil {
		t.Fatal(err)
	}
	if read(file).raw != read(st.Path()).raw {
		t.Fatal("latest commit missing from backup")
	}
	if err := BackupFile(ctx, st.Path(), file); err == nil {
		t.Fatal("overwrote an existing file")
	}
	if _, err := os.Stat(file); err != nil {
		t.Fatal(err)
	}
}

func TestTransferPathWindowsRoundTrip(t *testing.T) {
	st := openTest(t, t.TempDir())
	defer st.Close()
	src := `C:\Users\测试 & A\Voxt`
	doc, _ := json.Marshal(map[string]any{"dir": src + `\audio\file.wav`, "nested": []string{src, "keep this"}, "num": json.Number("10000000000000001")})
	if err := st.Documents().Put(ctx, "settings:app", doc); err != nil {
		t.Fatal(err)
	}
	for _, p := range [][2]string{{src, "/voxt-exported-library"}, {"/voxt-exported-library", src}} {
		if _, err := RewritePaths(ctx, st.Path(), p[0], p[1]); err != nil {
			t.Fatal(err)
		}
		got, _, err := st.Documents().Get(ctx, "settings:app")
		if err != nil || !json.Valid(got) {
			t.Fatalf("invalid JSON %s %v", got, err)
		}
		if p[1] == src && string(got) != string(doc) {
			t.Fatalf("got %s want %s", got, doc)
		}
	}
}

func TestTransferBackupAcrossUpgradeWithLiveWAL(t *testing.T) {
	dir := t.TempDir()
	saved := migrations
	t.Cleanup(func() { migrations = saved })
	migrations = saved[:7]
	early := openTest(t, dir)
	defer early.Close()
	const key = "settings:app"
	const doc = `{"version":4,"features":{"rewrite":{"prompt":"last write"}}}`
	if err := early.Documents().Put(ctx, key, []byte(doc)); err != nil {
		t.Fatal(err)
	}
	migrations = saved
	upgraded := openTest(t, dir)
	defer upgraded.Close()
	path := early.Path() + ".bak-7"
	data, err := ReadTransfer(ctx, path)
	if err != nil || data.Version != 7 || data.Docs[key] != doc {
		t.Fatalf("lost the latest pre-upgrade settings: %v, %v", data, err)
	}
	if v, err := CheckFile(ctx, upgraded.Path()); err != nil || v != Version() {
		t.Fatal(v, err)
	}
}
