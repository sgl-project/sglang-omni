package transfer

import (
	"bytes"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

type pair struct {
	a, b   string
	folder string
	req    SyncRequest
}

func devices(t *testing.T) pair {
	t.Helper()
	dir := t.TempDir()
	return pair{sampleDB(t), sampleDB(t), dir, SyncRequest{Folder: dir, Mode: Both, Password: []byte("secret-你好-example")}}
}

func (p pair) run(t *testing.T, db string, configure ...func(*SyncRequest)) SyncResult {
	t.Helper()
	r := p.req
	r.Options.Platform = "macos"
	if db == p.b {
		r.Options.Platform = "windows"
	}
	for _, f := range configure {
		f(&r)
	}
	got, err := Sync(t.Context(), db, r)
	if err != nil {
		t.Fatal("sync", db, err, got.Changes)
	}
	return got
}

func changeText(t *testing.T, db, k, v string) {
	t.Helper()
	edit(t, db, func(d *Data) { set(t, d, k, v) })
}

func mustHave(t *testing.T, db, key, value string) {
	t.Helper()
	got := option(mustRead(t, db), key)
	if got != string(marshal(value)) {
		t.Fatalf("got %s, want %s", got, value)
	}
}

func TestSyncSelectionAction(t *testing.T) {
	p := devices(t)
	p.req.Options.Sections = []string{Preferences}
	for _, step := range []struct{ from, to, action string }{
		{p.a, p.b, settings.SelectionRewrite},
		{p.b, p.a, settings.SelectionDictionary},
		{p.a, p.b, settings.SelectionTranscribe},
	} {
		edit(t, step.from, func(d *Data) {
			s := as[settings.Settings]([]byte(d.Docs[settings.Key]))
			s.Features.Transcribe.SelectionAction = step.action
			d.Docs[settings.Key] = string(marshal(s))
		})
		sent := p.run(t, step.from)
		if !sent.Published || step.action == settings.SelectionTranscribe && sent.Deletions != 1 {
			t.Fatalf("publish %q: published=%v deletions=%d", step.action, sent.Published, sent.Deletions)
		}
		if received := p.run(t, step.to); !received.Changed || received.Pending != 0 {
			t.Fatalf("receive %q: %+v", step.action, received.Changes)
		}
		p.run(t, step.from)
		for _, db := range []string{step.to, step.from} {
			if r := p.run(t, db); r.Published || r.Changed || r.Pending != 0 {
				t.Fatalf("echo or conflict for %q: %+v", step.action, r.Changes)
			}
			want := ""
			if step.action != "" {
				want = string(marshal(step.action))
			}
			if got := option(mustRead(t, db), selectionAction); got != want {
				t.Fatalf("sync %q: stored %q", step.action, got)
			}
		}
	}
}

func TestSyncBothDirectionsAndNoEcho(t *testing.T) {
	p := devices(t)
	edit(t, p.a, func(d *Data) {
		set(t, d, rewrite, "only in A")
		set(t, d, "audio.device", "mac-mic")
		d.Terms = []TermRow{exampleTerm("collision", "Alice")}
	})
	edit(t, p.b, func(d *Data) {
		set(t, d, meeting, "only in B")
		set(t, d, "audio.device", "win-mic")
		d.Terms = []TermRow{exampleTerm("collision", "Bob")}
	})
	a := p.run(t, p.a)
	b := p.run(t, p.b)
	if !a.Published || !b.Published || !b.Changed || a.DeviceID == b.DeviceID {
		t.Fatal("pairing failed")
	}
	p.run(t, p.a)
	p.run(t, p.b)
	for _, db := range []string{p.a, p.b} {
		r := p.run(t, db)
		if r.Published || r.Changed {
			t.Fatal("echo", r.Published, r.Changes)
		}
		mustHave(t, db, rewrite, "only in A")
		mustHave(t, db, meeting, "only in B")
		if len(mustRead(t, db).Terms) != 2 {
			t.Fatal("term collision")
		}
	}
	mustHave(t, p.a, "audio.device", "mac-mic")
	mustHave(t, p.b, "audio.device", "win-mic")
	files, err := os.ReadDir(p.folder)
	if err != nil || len(files) != 2 {
		t.Fatal(files, err)
	}
	for _, f := range files {
		data, err := os.ReadFile(filepath.Join(p.folder, f.Name()))
		if err != nil || !bytes.HasPrefix(data, []byte(magic)) || bytes.Contains(data, []byte("only in")) {
			t.Fatal("plaintext file")
		}
	}
	// Neither machine needs wall clock ordering or matching local IDs.
	changeText(t, p.a, rewrite, "A new")
	changeText(t, p.b, meeting, "B new")
	p.run(t, p.a)
	p.run(t, p.b)
	p.run(t, p.a)
	mustHave(t, p.a, meeting, "B new")
	mustHave(t, p.b, rewrite, "A new")
	edit(t, p.a, func(d *Data) {
		for n, x := range d.Terms {
			if x.Term == "Alice" {
				d.Terms[n].Term = "Alice Renamed"
			}
		}
	})
	p.run(t, p.a)
	p.run(t, p.b)
	terms := mustRead(t, p.b).Terms
	if len(terms) != 2 || !slices.ContainsFunc(terms, func(x TermRow) bool { return x.Term == "Alice Renamed" }) {
		t.Fatal("rename failed", terms)
	}
	edit(t, p.b, func(d *Data) {
		d.Terms = slices.DeleteFunc(d.Terms, func(x TermRow) bool { return x.Term == "Bob" })
	})
	p.run(t, p.b)
	p.run(t, p.a)
	p.run(t, p.b)
	if len(mustRead(t, p.a).Terms) != 1 || len(mustRead(t, p.b).Terms) != 1 {
		t.Fatal("resurrected tombstone")
	}
}

func TestSyncConcurrentChangesAndDeleteConflict(t *testing.T) {
	p := devices(t)
	edit(t, p.a, func(d *Data) {
		set(t, d, rewrite, "base")
		d.Terms = []TermRow{exampleTerm("x", "Tool")}
		d.Terms[0].Aliases = []string{"old"}
	})
	p.run(t, p.a)
	p.run(t, p.b)
	p.run(t, p.a)
	edit(t, p.a, func(d *Data) { d.Terms[0].Aliases = []string{"mac"}; d.Terms[0].Note = "from mac" })
	edit(t, p.b, func(d *Data) { d.Terms[0].Aliases = []string{"old", "win"} })
	p.run(t, p.a)
	p.run(t, p.b)
	p.run(t, p.a)
	for _, db := range []string{p.a, p.b} {
		w := mustRead(t, db).Terms[0]
		if !slices.Equal(w.Aliases, []string{"mac", "win"}) || w.Note != "from mac" {
			t.Error("three-way merge", w)
		}
	}
	edit(t, p.a, func(d *Data) { set(t, d, rewrite, "left"); d.Terms = nil })
	edit(t, p.b, func(d *Data) { set(t, d, rewrite, "right"); d.Terms[0].Note = "revised" })
	p.run(t, p.a)
	before := mustRead(t, p.b)
	out, err := Sync(t.Context(), p.b, p.req)
	if !errors.Is(err, ErrConflict) || out.Plan.Count(Conflict) != 2 || !strings.Contains(string(marshal(out.Changes)), "delete-vs-edit") {
		t.Fatal(out.Changes, err)
	}
	if fingerprint(before) != fingerprint(mustRead(t, p.b)) {
		t.Fatal("partial sync during conflict")
	}
	stale := p.req
	stale.Options.Policy = Remote
	stale.Expect = out.Token
	changeText(t, p.b, rewrite, "edited after preview")
	if _, err := Sync(t.Context(), p.b, stale); !errors.Is(err, ErrStale) {
		t.Fatal(err)
	}
	out, err = Sync(t.Context(), p.b, p.req)
	if !errors.Is(err, ErrConflict) {
		t.Fatal(err)
	}
	p.run(t, p.b, func(r *SyncRequest) {
		r.Expect = out.Token
		r.Options.Policy = Local
		r.Options.Choices = map[string]string{"option/" + rewrite: Remote}
	})
	p.run(t, p.a)
	p.run(t, p.b)
	for _, db := range []string{p.a, p.b} {
		mustHave(t, db, rewrite, "left")
		got := mustRead(t, db)
		if len(got.Terms) != 1 || got.Terms[0].Note != "revised" {
			t.Fatal("conflict not resolved", got.Terms)
		}
	}
}

func TestSyncOneWayOfflineAndInvalidFiles(t *testing.T) {
	p := devices(t)
	send := func(r *SyncRequest) { r.Mode = Send }
	recv := func(r *SyncRequest) { r.Mode = Receive }
	changeText(t, p.a, rewrite, "authoritative")
	changeText(t, p.b, meeting, "local only")
	a := p.run(t, p.a, send)
	b := p.run(t, p.b, recv)
	if !a.Published || b.Published || !b.Changed {
		t.Fatal("bad one-way behavior")
	}
	p.run(t, p.a, send)
	if option(mustRead(t, p.a), meeting) != "" {
		t.Fatal("received in send mode")
	}
	if files, _ := os.ReadDir(p.folder); len(files) != 1 {
		t.Error("receive-only publication")
	}
	wrong := p.req
	wrong.Password = []byte("wrong-one")
	if _, err := Sync(t.Context(), p.b, wrong); !errors.Is(err, ErrPassword) {
		t.Fatal(err)
	}
	path := filepath.Join(p.folder, a.DeviceID+extension)
	old, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(path, path+".part"); err != nil {
		t.Fatal(err)
	}
	p.run(t, p.b, recv)
	mustHave(t, p.b, rewrite, "authoritative")
	changeText(t, p.a, rewrite, "offline revision")
	p.run(t, p.a, send)
	p.run(t, p.b, recv)
	mustHave(t, p.b, rewrite, "offline revision")
	if err := os.WriteFile(path, old, 0600); err != nil {
		t.Fatal(err)
	}
	p.run(t, p.b, recv)
	mustHave(t, p.b, rewrite, "offline revision")
	old[len(old)-1] ^= 3
	if err := os.WriteFile(path, old, 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := Sync(t.Context(), p.b, p.req); !errors.Is(err, ErrPassword) {
		t.Fatal(err)
	}
	bad := p.req
	bad.Folder = filepath.Dir(p.a)
	if _, err := Sync(t.Context(), p.a, bad); !errors.Is(err, ErrFolder) {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(p.folder, "conflicted copy.voxtsync"), old, 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := Sync(t.Context(), p.b, p.req); !errors.Is(err, ErrFork) {
		t.Fatal(err)
	}
}
