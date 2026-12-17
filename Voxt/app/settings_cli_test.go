package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
)

func TestSettingsCLIRewrite(t *testing.T) {
	const pw = "offline-test-only"
	const prompt = "请简洁改写\nDo not change names."
	const local = "Keep punctuation."
	ctx := t.Context()
	library := func(value string) *sqlitestore.Store {
		t.Helper()
		st, err := sqlitestore.Open(ctx, t.TempDir())
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := st.Close(); err != nil {
				t.Error(err)
			}
		})
		s := settings.Defaults()
		s.Features.Rewrite.Prompt = value
		s.Features.Meeting.Prompt = "unrelated-private-content"
		raw, err := json.Marshal(s)
		if err != nil {
			t.Fatal(err)
		}
		if err := st.Documents().Put(ctx, settings.Key, raw); err != nil {
			t.Fatal(err)
		}
		return st
	}
	src, dst := library(prompt), library(local)
	read := func(st *sqlitestore.Store) []byte {
		t.Helper()
		raw, ok, err := st.Documents().Get(ctx, settings.Key)
		if !ok || err != nil {
			t.Fatal(err)
		}
		return raw
	}
	beforeSrc, beforeDst := read(src), read(dst)
	dir := t.TempDir()
	file := filepath.Join(dir, "改写.voxtsettings")
	run := func(command, path, pass string, want int) string {
		t.Helper()
		var out, stderr bytes.Buffer
		args := []string{command, "--db", path, "--password-stdin", file}
		got := settingsCLI(args, strings.NewReader(pass), &out, &stderr)
		if got != want || (got != exitOK && out.Len() != 0) || (got == exitOK && stderr.Len() != 0) {
			t.Fatalf("%s exit %d, want %d, output %d bytes, stderr %d bytes", command, got, want, out.Len(), stderr.Len())
		}
		for _, secret := range []string{pw, prompt, local, "unrelated-private-content"} {
			if strings.Contains(stderr.String(), secret) {
				t.Fatal("private text in diagnostics")
			}
		}
		return out.String()
	}
	for _, p := range []string{"", "short", "            ", "first line\nsecond line", strings.Repeat("x", 1025)} {
		run("export-rewrite", src.Path(), p, exitUsage)
	}
	missing := filepath.Join(dir, "absent.db")
	run("export-rewrite", missing, pw, exitUnreadable)
	if _, err := os.Stat(missing); !errors.Is(err, os.ErrNotExist) {
		t.Fatal("created a missing library")
	}
	if out := run("export-rewrite", src.Path(), pw+"\r\n", exitOK); out != "" {
		t.Fatal("export echoed content")
	}
	contents, err := os.ReadFile(file)
	if err != nil || len(contents) == 0 || bytes.Contains(contents, []byte("简洁")) {
		t.Fatal("expected encrypted output", err)
	}
	run("export-rewrite", dst.Path(), pw, exitInterrupted)
	if again, err := os.ReadFile(file); err != nil || !bytes.Equal(again, contents) {
		t.Fatal("overwrote the first export", err)
	}
	run("preview-rewrite", dst.Path(), "wrong password", exitInterrupted)
	got := run("preview-rewrite", dst.Path(), pw+"\n", exitOK)
	var preview map[string]string
	if err := json.Unmarshal([]byte(got), &preview); err != nil || len(preview) != 2 || preview["local"] != local || preview["incoming"] != prompt {
		t.Fatal("preview did not contain just the two prompts", err)
	}
	contents[len(contents)-1] ^= 1
	for _, bad := range [][]byte{contents, []byte(`{"plaintext":true}`)} {
		if err := os.WriteFile(file, bad, 0600); err != nil {
			t.Fatal(err)
		}
		run("preview-rewrite", dst.Path(), pw, exitInterrupted)
	}
	if !bytes.Equal(beforeSrc, read(src)) || !bytes.Equal(beforeDst, read(dst)) {
		t.Fatal("library changed during transfer")
	}
}
