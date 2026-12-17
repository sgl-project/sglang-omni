package transfer

import (
	"errors"
	"slices"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/appctx"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/snippet"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
)

func TestUndoKeepsLaterEditsAndChecksSelection(t *testing.T) {
	ctx := t.Context()
	db := sampleDB(t)
	edit(t, db, func(d *Data) {
		set(t, d, rewrite, "original")
		set(t, d, meeting, "original meeting")
		d.Terms = []TermRow{exampleTerm("a", "Local")}
	})
	d := mustRead(t, db)
	src := d.Clone()
	set(t, &src, rewrite, "imported")
	set(t, &src, meeting, "imported meeting")
	src.Terms = append(src.Terms, exampleTerm("b", "Imported"), exampleTerm("c", "Edited"))
	p := previewed(t, d, exported(t, src, Source{}), Options{Policy: Remote})
	r, err := Commit(ctx, db, p)
	if err != nil || !r.Changed {
		t.Fatal(r, err)
	}
	edit(t, db, func(d *Data) {
		set(t, d, meeting, "typed after import")
		set(t, d, "dictionary.notes", "later notes")
		set(t, d, "general.mainLanguage", "zh")
		for i := range d.Terms {
			if d.Terms[i].Term == "Edited" {
				d.Terms[i].Note = "later change"
			}
		}
		d.Terms = append(d.Terms, exampleTerm("z", "Later"))
	})
	preview := func(id string, sections ...string) Plan {
		t.Helper()
		u, err := RestorePlan(ctx, db, id, Options{Sections: sections})
		if err != nil {
			t.Fatal(err)
		}
		return u
	}
	if _, err := RestorePlan(ctx, db, r.Backup, Options{Sections: []string{"unsupported"}}); err == nil {
		t.Error("invalid section accepted")
	}
	u := preview(r.Backup, Prompts)
	if len(u.After.Terms) != 4 || option(u.After, rewrite) != `"original"` || option(u.After, meeting) != `"typed after import"` || option(u.After, "dictionary.notes") != `"later notes"` || option(u.After, "general.mainLanguage") != `"zh"` {
		t.Error("undo affected a later edit or an unselected category")
	}
	if !slices.ContainsFunc(u.Changes, func(c Change) bool {
		return c.Key == "option/"+meeting && c.Action == Skip && c.Reason == "edited-later"
	}) || len(u.Changes) != 2 {
		t.Error("expected a reviewed skip", u.Changes)
	}
	if preview(r.Backup, Dictionary).Token == u.Token || preview(r.Backup, Prompts).Token != u.Token {
		t.Fatal("unstable or unscoped token")
	}
	edit(t, db, func(d *Data) { set(t, d, "privacy.sendWindow", true) })
	if _, err := Commit(ctx, db, u); !errors.Is(err, sqlitestore.ErrChanged) {
		t.Fatal("stale undo", err)
	}
	result, err := Commit(ctx, db, preview(r.Backup, Prompts))
	if err != nil {
		t.Fatal(err)
	}
	u = preview(r.Backup, Dictionary)
	if len(u.After.Terms) != 3 || u.Count(Remove) != 1 || u.Count(Skip) != 1 || !slices.ContainsFunc(u.After.Terms, func(row TermRow) bool { return row.Note == "later change" }) || !slices.ContainsFunc(u.After.Terms, func(row TermRow) bool { return row.Term == "Later" }) {
		t.Fatal("unsafe dictionary undo", u.Changes)
	}
	if _, err := Commit(ctx, db, u); err != nil {
		t.Fatal(err)
	}
	if preview(r.Backup).Changed() {
		t.Fatal("undo should be idempotent")
	}
	redo := preview(result.Backup)
	if option(redo.After, rewrite) != `"imported"` || option(redo.After, meeting) != `"typed after import"` || len(redo.After.Terms) != 3 {
		t.Fatal("redo undid a later change")
	}
}

// Deletion and recreation with an unrelated row are both possible in sync.
func TestUndoKeepsNewObjectsAndDictionaryDependencies(t *testing.T) {
	db := sampleDB(t)
	edit(t, db, func(d *Data) {
		d.Docs[snippet.Key] = `{"snippets":[{"id":"old","trigger":"work","text":"prior"}]}`
		d.Terms = []TermRow{exampleTerm("old", "Local")}
	})
	before := mustRead(t, db)
	next := before.Clone()
	next.Profiles = append(next.Profiles, ProfileRow{ID: "extra", Name: "New"})
	next.Terms = []TermRow{exampleTerm("new", "Imported")}
	next.Terms[0].Profile = "extra"
	next.Docs[snippet.Key] = `{"snippets":[{"id":"new","trigger":"in","text":"temporary"}]}`
	next.Docs[appctx.Key] = `{"version":1,"groups":[{"id":"foo","name":"New team","prompt":"test"}]}`
	p := Plan{Before: before, After: next}
	p.sign("test-sync")
	r, err := Commit(t.Context(), db, p)
	if err != nil {
		t.Fatal(err)
	}
	edit(t, db, func(d *Data) {
		keep := exampleTerm("keep", "Saved later")
		keep.Profile = "extra"
		d.Terms = append(d.Terms, keep)
		d.Docs[snippet.Key] = `{"local":true,"snippets":[{"id":"new","trigger":"in","text":"temporary"},{"id":"later","trigger":"hi","text":"keep me"}]}`
		d.Docs[appctx.Key] = `{"version":1,"groups":[{"id":"foo","name":"New team","prompt":"edited locally"}]}`
	})
	u, err := RestorePlan(t.Context(), db, r.Backup, Options{})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Commit(t.Context(), db, u); err != nil {
		t.Fatal(err)
	}
	got := mustRead(t, db)
	if len(got.Profiles) != 2 || len(got.Terms) != 2 || !strings.Contains(got.Docs[appctx.Key], "edited locally") {
		t.Fatal("undo lost a later edit", u.Changes)
	}
	raw := got.Docs[snippet.Key]
	if !strings.Contains(raw, "prior") || !strings.Contains(raw, "keep me") || !strings.Contains(raw, `"local":true`) || strings.Contains(raw, "temporary") {
		t.Error("wrong snippet undo", raw)
	}
}

func TestPublishAloneDoesNotCreateUndo(t *testing.T) {
	p := devices(t)
	send := func(r *SyncRequest) { r.Mode = Send }
	p.run(t, p.a, send)
	changeText(t, p.a, rewrite, "later local edit")
	r := p.run(t, p.a, send)
	h, err := History(p.a)
	if err != nil || len(h) != 0 || r.Backup != "" || !r.Published {
		t.Fatal("send-only created a local write undo", h, err)
	}
}

func TestUndoRefusesLegacySnapshots(t *testing.T) {
	db := sampleDB(t)
	old := mustRead(t, db)
	const id = "20250101T120000.000000000Z-abc01234.undo"
	if err := locked(db, func(dir string, key []byte) error {
		return savePrivate(dir, id, key, old)
	}); err != nil {
		t.Fatal(err)
	}
	changeText(t, db, rewrite, "latest")
	if _, err := RestorePlan(t.Context(), db, id, Options{}); !errors.Is(err, ErrLegacyUndo) {
		t.Fatal("unscoped restore allowed", err)
	}
	mustHave(t, db, rewrite, "latest")
}

func TestUndoPreservesNewProviderAndShortcutEdits(t *testing.T) {
	db := sampleDB(t)
	before := mustRead(t, db)
	after := before.Clone()
	provider := settings.Provider{ID: "deepseek", Model: "chat", Endpoint: "https://approved.example/v1"}
	set(t, &after, "providers.llm", []settings.Provider{provider})
	set(t, &after, "features.returnFinishes", !as[bool]([]byte(option(before, "features.returnFinishes"))))
	p := Plan{Before: before, After: after}
	p.sign("test-import")
	r, err := Commit(t.Context(), db, p)
	if err != nil {
		t.Fatal(err)
	}
	edit(t, db, func(d *Data) {
		provider.Endpoint = "https://local.example/v1"
		set(t, d, "providers.llm", []settings.Provider{provider})
		set(t, d, "features.strictShortcuts", !as[bool]([]byte(option(*d, "features.strictShortcuts"))))
	})
	u, err := RestorePlan(t.Context(), db, r.Backup, Options{Sections: []string{Services, Shortcuts}, Vacant: func(string) bool { return true }})
	if err != nil || u.Changed() || u.Count(Skip) != 2 {
		t.Fatal("a newer binding or service edit was overwritten", err, u.Changes)
	}
}
