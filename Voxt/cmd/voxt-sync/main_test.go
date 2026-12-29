package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/datadir"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
	"github.com/sgl-project/sglang-omni/Voxt/internal/transfer"
)

func clientDB(t *testing.T, dir, value string) string {
	t.Helper()
	s, err := sqlitestore.Open(t.Context(), dir)
	if err != nil {
		t.Fatal(err)
	}
	doc := settings.Defaults()
	doc.Features.Translate.Prompt = value
	doc.Audio.Devices = []string{"local-only"}
	doc.Appearance.Theme = settings.ThemeDark
	b, err := json.Marshal(doc)
	if err != nil {
		t.Fatal(err)
	}
	if err = s.Documents().Put(t.Context(), settings.Key, b); err != nil {
		t.Fatal(err)
	}
	if err = s.Close(); err != nil {
		t.Fatal(err)
	}
	return s.Path()
}

func invoke(t *testing.T, input string, argv ...string) string {
	t.Helper()
	var out, stderr bytes.Buffer
	if err := run(t.Context(), argv, strings.NewReader(input), &out, &stderr); err != nil {
		t.Fatalf("%s: %v", argv[0], err)
	}
	return out.String()
}

func TestCLIReviewEncryptedAndRollback(t *testing.T) {
	home := t.TempDir()
	for _, name := range []string{"HOME", "APPDATA", "XDG_CONFIG_HOME"} {
		t.Setenv(name, home)
	}
	from := clientDB(t, t.TempDir(), "incoming")
	to := clientDB(t, t.TempDir(), "original")
	file := filepath.Join(t.TempDir(), "settings.voxtsettings")
	const pw = "test-password\r\n"
	invoke(t, pw, "export", "--db", from, "--out", file, "--password-file", "-", "--sections", "all")
	d, err := os.ReadFile(file)
	if err != nil || bytes.Contains(d, []byte("incoming")) {
		t.Fatal("unsealed", err)
	}
	subset := filepath.Join(t.TempDir(), "part.voxtsettings")
	invoke(t, pw, "export", "--in", file, "--db", from, "--out", subset, "--sections", "prompts", "--password-file", "-")
	info := invoke(t, pw, "inspect", "--in", subset, "--db", to, "--password-file", "-")
	if strings.Contains(info, "appearance") || strings.Contains(info, "incoming") || !strings.Contains(info, "prompts") {
		t.Fatal("wrong file selection or leaked content")
	}
	argv := []string{"preview", "--db", to, "--in", file, "--password-file", "-", "--resolve", "remote"}
	var plan transfer.Plan
	if err := json.Unmarshal([]byte(invoke(t, pw, argv...)), &plan); err != nil || plan.Token == "" || plan.Count(transfer.Conflict) != 0 {
		t.Fatal("preview", err)
	}
	argv[0] = "import"
	if err := run(t.Context(), argv, strings.NewReader(pw), &bytes.Buffer{}, &bytes.Buffer{}); !errors.Is(err, transfer.ErrStale) {
		t.Fatal("unreviewed import", err)
	}
	if err := run(t.Context(), append(argv, "--expect", "bad"), strings.NewReader(pw), &bytes.Buffer{}, &bytes.Buffer{}); !errors.Is(err, transfer.ErrStale) {
		t.Fatal("invalid token", err)
	}
	var r transfer.Result
	if err := json.Unmarshal([]byte(invoke(t, pw, append(argv, "--expect", plan.Token)...)), &r); err != nil || !r.Changed || r.Backup == "" {
		t.Fatal(r, err)
	}
	doc, _, err := sqlitestore.ReadDocument(t.Context(), to, settings.Key)
	if err != nil || !bytes.Contains(doc, []byte("incoming")) {
		t.Fatal(err)
	}
	undo := []string{"restore", "--db", to, "--id", r.Backup}
	if err := json.Unmarshal([]byte(invoke(t, "", undo...)), &plan); err != nil {
		t.Fatal(err)
	}
	invoke(t, "", append(undo, "--expect", plan.Token)...)
	doc, _, err = sqlitestore.ReadDocument(t.Context(), to, settings.Key)
	if err != nil || !bytes.Contains(doc, []byte("original")) {
		t.Fatal(err)
	}
}

func TestCLIRejectsUnsafeOperations(t *testing.T) {
	for _, bad := range [][]string{
		{"sync", "--watch", "--resolve", "remote"}, {"sync", "--watch", "--approve", "llm.x=https://my.example"},
		{"sync", "--preview", "--watch"}, {"export", "--resolve", "x"}, {"import", "--choose", "bad=unknown"},
		{"import", "--watch"}, {"backup", "--preview"}, {"export", "unexpected"},
	} {
		if _, err := parse(bad); err == nil {
			t.Fatal("accepted invalid options", bad)
		}
	}
	for _, s := range []string{"", "1234567", "        ", "abcdefgh\nmore", "abcdefgh\x00x", strings.Repeat("a", 1025)} {
		if _, err := (args{passwordFile: "-"}).password(strings.NewReader(s)); err == nil {
			t.Fatal("weak or ambiguous password accepted")
		}
	}
	dir := t.TempDir()
	for _, name := range []string{"HOME", "APPDATA", "XDG_CONFIG_HOME"} {
		t.Setenv(name, dir)
	}
	db, home, err := defaultDB()
	if err != nil || !strings.HasPrefix(db, dir) {
		t.Fatal("unexpected default location")
	}
	if err := os.MkdirAll(home, 0700); err != nil {
		t.Fatal(err)
	}
	custom := t.TempDir()
	file := clientDB(t, custom, "test")
	if err := datadir.WriteJSON(filepath.Join(home, datadir.LocationFile), datadir.Location{Dir: custom}); err != nil {
		t.Fatal(err)
	}
	db, _, err = defaultDB()
	if err != nil || db != file {
		t.Fatal("custom data folder not honored", err)
	}
	for _, path := range []string{filepath.Join(home, datadir.MoveFile), filepath.Join(home, datadir.ResetFile), filepath.Join(custom, datadir.ImportFile)} {
		if err := os.WriteFile(path, []byte("{}"), 0600); err != nil {
			t.Fatal(err)
		}
		if err := (args{db: db}).canWrite(); err == nil || !strings.Contains(err.Error(), "pending") {
			t.Fatal("did not honor pending action", err)
		}
		if err := os.Remove(path); err != nil {
			t.Fatal(err)
		}
	}
	for _, n := range []string{"voxt", "VoxtNew", "VOXT.EXE", "Voxt-Sync-App.exe"} {
		if !clientName(n) {
			t.Fatal(n)
		}
	}
	for _, n := range []string{"voxt-sync", "voxtnew-helper.exe", "myvoxt.exe"} {
		if clientName(n) {
			t.Fatal(n)
		}
	}
}

func TestCLIRejectsReplacingAnExport(t *testing.T) {
	db := clientDB(t, t.TempDir(), "source")
	f := filepath.Join(t.TempDir(), "old.voxtsettings")
	if err := os.WriteFile(f, []byte("keep"), 0600); err != nil {
		t.Fatal(err)
	}
	cmd := []string{"export", "--db", db, "--out", f, "--password-file", "-"}
	const pass = "synthetic-export"
	if err := run(t.Context(), cmd, strings.NewReader(pass), &bytes.Buffer{}, &bytes.Buffer{}); err == nil {
		t.Fatal("overwrote existing file")
	}
	got, err := os.ReadFile(f)
	if err != nil || string(got) != "keep" {
		t.Fatal("lost prior export", err)
	}
	invoke(t, pass, append(cmd, "--replace")...)
	if _, err := transfer.ReadFile(t.Context(), f, []byte(pass), transfer.Source{}); err != nil {
		t.Fatal("explicit replace", err)
	}
}

func TestCLISelfTest(t *testing.T) {
	if result := invoke(t, "", "selftest"); !strings.Contains(result, `"result":"PASS"`) {
		t.Fatal(result)
	}
	if err := run(t.Context(), []string{"selftest", "--db", "other"}, nil, &bytes.Buffer{}, &bytes.Buffer{}); err == nil {
		t.Fatal("selftest accepted an external file")
	}
	value, err := (args{passwordFile: "-"}).password(strings.NewReader("first-line\r\n"))
	if err != nil || string(value) != "first-line" {
		t.Fatal("incorrect CRLF handling")
	}
}
