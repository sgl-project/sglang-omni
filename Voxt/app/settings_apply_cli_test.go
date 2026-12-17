package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/datadir"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
)

func TestSettingsCLIReviewedWrite(t *testing.T) {
	ctx := t.Context()
	newLibrary := func(prompt string) *sqlitestore.Store {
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
		s.Features.Rewrite.Prompt = prompt
		s.Features.Meeting.Prompt = "separate meeting prompt"
		raw, err := json.Marshal(s)
		if err != nil {
			t.Fatal(err)
		}
		raw = append(raw[:len(raw)-1], []byte(`,"future":{"nested":10000000000000001}}`)...)
		if err := st.Documents().Put(ctx, settings.Key, raw); err != nil {
			t.Fatal(err)
		}
		return st
	}
	const local, incoming, pw = "我写的提示词", "A new Rewrite prompt", "synthetic-secret"
	src, dst := newLibrary(incoming), newLibrary(local)
	f := filepath.Join(t.TempDir(), "rewrite.voxtsettings")
	blocked := false
	saved := lockForSettingsWrite
	lockForSettingsWrite = func() bool { return !blocked }
	t.Cleanup(func() { lockForSettingsWrite = saved })
	run := func(cmd, pass, expect string, want int) string {
		t.Helper()
		db := dst.Path()
		if cmd == "export-rewrite" {
			db = src.Path()
		}
		args := []string{cmd, "--db", db, "--password-stdin"}
		if expect != "" {
			args = append(args, "--expect", expect)
		}
		if cmd != "undo-rewrite" {
			args = append(args, f)
		}
		var out, log bytes.Buffer
		code := settingsCLI(args, strings.NewReader(pass+"\n"), &out, &log)
		if code != want || want != exitOK && out.Len() > 0 {
			t.Fatalf("unexpected result from %s (%d, want %d)", cmd, code, want)
		}
		for _, private := range []string{incoming, local, pw, "separate meeting prompt"} {
			if strings.Contains(log.String(), private) {
				t.Fatal("private text in diagnostics")
			}
		}
		return out.String()
	}
	read := func(key string) string {
		t.Helper()
		data, _, err := dst.Documents().Get(ctx, key)
		if err != nil {
			t.Fatal(err)
		}
		return string(data)
	}
	edit := func(from, to string) {
		t.Helper()
		raw := read(settings.Key)
		changed := strings.Replace(raw, from, to, 1)
		if raw == changed {
			t.Fatal("fixture mismatch")
		}
		if err := dst.Documents().Put(ctx, settings.Key, []byte(changed)); err != nil {
			t.Fatal(err)
		}
	}
	review := func(command string) string {
		t.Helper()
		var v struct{ Token, Local, Incoming string }
		raw := run(command, pw, "", exitOK)
		if err := json.Unmarshal([]byte(raw), &v); err != nil || len(v.Token) != 64 || v.Local == v.Incoming || strings.Contains(raw, "separate meeting prompt") {
			t.Fatal("invalid preview", err)
		}
		return v.Token
	}
	const key = "settings:rewrite-undo"
	run("export-rewrite", pw, "", exitOK)
	before := read(settings.Key)
	first := review("apply-rewrite")
	if before != read(settings.Key) || read(key) != "" {
		t.Fatal("preview wrote to the destination")
	}
	run("apply-rewrite", "incorrect-password", first, exitInterrupted)
	blocked = true
	run("apply-rewrite", pw, first, exitInterrupted)
	blocked = false
	marker := filepath.Join(filepath.Dir(dst.Path()), datadir.ImportFile)
	if err := os.WriteFile(marker, []byte("{}"), 0600); err != nil {
		t.Fatal(err)
	}
	run("apply-rewrite", pw, first, exitInterrupted)
	if err := os.Remove(marker); err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(f); err != nil {
		t.Fatal(err)
	}
	run("export-rewrite", pw, "", exitOK)
	run("apply-rewrite", pw, first, exitInterrupted)
	if before != read(settings.Key) || read(key) != "" {
		t.Fatal("stale source wrote to the library")
	}
	current := review("apply-rewrite")
	edit("separate meeting prompt", "updated meeting")
	run("apply-rewrite", pw, current, exitInterrupted)
	if read(key) != "" {
		t.Fatal("stale destination wrote an undo record")
	}
	current = review("apply-rewrite")
	run("apply-rewrite", pw, current, exitOK)
	after, undo := read(settings.Key), read(key)
	if !strings.Contains(after, incoming) || !strings.Contains(after, "10000000000000001") || undo == "" || strings.Contains(undo, local) || strings.Contains(undo, incoming) {
		t.Fatal("invalid stored change or undo")
	}
	var repeat struct{ Token string }
	if err := json.Unmarshal([]byte(run("apply-rewrite", pw, "", exitOK)), &repeat); err != nil || repeat.Token == "" {
		t.Fatal("missing repeat review")
	}
	run("apply-rewrite", pw, repeat.Token, exitOK)
	run("apply-rewrite", pw, current, exitInterrupted)
	if read(key) != undo {
		t.Fatal("repeat replaced the undo record")
	}
	run("undo-rewrite", "incorrect-password", "", exitInterrupted)
	old := review("undo-rewrite")
	edit("updated meeting", "after import")
	run("undo-rewrite", pw, old, exitInterrupted)
	edit(incoming, "later edit")
	run("undo-rewrite", pw, "", exitInterrupted)
	if !strings.Contains(read(settings.Key), "later edit") || read(key) != undo {
		t.Fatal("lost a later edit")
	}
	edit("later edit", incoming)
	run("undo-rewrite", pw, review("undo-rewrite"), exitOK)
	got := read(settings.Key)
	if !strings.Contains(got, local) || !strings.Contains(got, "after import") || !strings.Contains(got, "10000000000000001") || read(key) != "" {
		t.Fatal("undo changed unrelated settings")
	}
	run("undo-rewrite", pw, "", exitInterrupted)
}
