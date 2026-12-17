package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/transfer"
)

func TestSettingsFileCannotFallBackToPlaintext(t *testing.T) {
	db := clientDB(t, t.TempDir(), "private fixture")
	dst := clientDB(t, t.TempDir(), "destination")
	path := filepath.Join(t.TempDir(), "settings.voxtsettings")
	fail := func(input string, argv ...string) {
		t.Helper()
		var out, log bytes.Buffer
		err := run(t.Context(), argv, strings.NewReader(input), &out, &log)
		if err == nil || out.Len() != 0 || strings.Contains(err.Error()+log.String(), "private fixture") {
			t.Errorf("expected a clean refusal for %v", argv)
		}
	}
	fail("", "export", "--db", db, "--out", path)
	if _, err := os.Stat(path); !os.IsNotExist(err) {
		t.Fatal("passwordless export created a file")
	}
	raw, err := transfer.Read(t.Context(), db)
	if err != nil {
		t.Fatal(err)
	}
	doc, err := transfer.Export(raw, transfer.Source{})
	if err != nil {
		t.Fatal(err)
	}
	data, err := json.Marshal(doc)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	const pass = "synthetic-file-password\n"
	args := []string{"preview", "--db", dst, "--in", path}
	fail("", args...)
	fail(pass, append(args, "--password-file", "-")...)
	fail(pass, append(args, "--read-unencrypted", "--password-file", "-")...)
	invoke(t, "", append(args, "--read-unencrypted")...)
	library := filepath.Join(t.TempDir(), "backup.voxtlibrary")
	invoke(t, "", "backup", "--db", db, "--out", library)
	fail(pass, "preview", "--db", dst, "--in", library, "--password-file", "-")
	invoke(t, "", "preview", "--db", dst, "--in", library, "--read-unencrypted")
	out := filepath.Join(t.TempDir(), "encrypted.voxtsettings")
	invoke(t, pass, "export", "--db", db, "--in", path, "--read-unencrypted", "--out", out, "--password-file", "-")
	fail("", "preview", "--db", dst, "--in", out, "--read-unencrypted")
	if b, err := os.ReadFile(out); err != nil || !bytes.HasPrefix(b, []byte("VOXT-SEALED-1\n")) || bytes.Contains(b, []byte("private fixture")) {
		t.Fatal("legacy conversion left readable text", err)
	}
	fail("", "sync", "--db", db, "--folder", t.TempDir(), "--read-unencrypted")
}
