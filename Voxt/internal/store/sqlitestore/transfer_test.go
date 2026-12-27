package sqlitestore

import (
	"context"
	"errors"
	"testing"
)

func TestTransferBatchAndRollback(t *testing.T) {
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
}
