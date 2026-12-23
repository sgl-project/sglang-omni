package transfer

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/appctx"
	"github.com/sgl-project/sglang-omni/Voxt/internal/datadir"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/snippet"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
)

func sampleDB(t *testing.T) string {
	t.Helper()
	st, err := sqlitestore.Open(t.Context(), t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	if err := st.Documents().Put(t.Context(), settings.Key, marshal(settings.Defaults())); err != nil {
		t.Fatal(err)
	}
	if err := st.Close(); err != nil {
		t.Fatal(err)
	}
	return st.Path()
}

func mustRead(t *testing.T, path string) Data {
	t.Helper()
	d, err := Read(t.Context(), path)
	if err != nil {
		t.Fatal(err)
	}
	return d
}

func set(t *testing.T, d *Data, key string, value any) {
	t.Helper()
	obj := as[object]([]byte(d.Docs[settings.Key]))
	put(obj, key, marshal(value))
	d.Docs[settings.Key] = string(marshal(obj))
}

func edit(t *testing.T, path string, change func(*Data)) {
	t.Helper()
	d := mustRead(t, path)
	next := d.Clone()
	change(&next)
	if err := sqlitestore.ApplyTransfer(t.Context(), path, d, next); err != nil {
		t.Fatal(err)
	}
}

func option(d Data, k string) string {
	return string(get(as[object]([]byte(d.Docs[settings.Key])), k))
}

func exported(t *testing.T, d Data, src Source) Document {
	t.Helper()
	doc, err := Export(d, src)
	if err != nil {
		t.Fatal(err)
	}
	return doc
}

func previewed(t *testing.T, d Data, doc Document, o Options) Plan {
	t.Helper()
	p, err := Preview(d, doc, o)
	if err != nil {
		t.Fatal(err)
	}
	return p
}

const rewrite = "features.rewrite.prompt"
const meeting = "features.meeting.prompt"
const selectionAction = "features.transcribe.selectionAction"

func TestSelectionActionTransfer(t *testing.T) {
	ctx := t.Context()
	src := Source{Sections: []string{Preferences}}
	opt := Options{Sections: src.Sections}
	for _, action := range []string{settings.SelectionRewrite, settings.SelectionDictionary, settings.SelectionTranscribe} {
		db := sampleDB(t)
		source := mustRead(t, db)
		if action != settings.SelectionTranscribe {
			set(t, &source, selectionAction, action)
		}
		doc := exported(t, source, src)
		item, ok := itemsByKey(doc)["option/"+selectionAction]
		if action == settings.SelectionTranscribe {
			if ok {
				t.Fatal("default export would break older v8 clients")
			}
			changeText(t, db, selectionAction, settings.SelectionRewrite)
			doc.Items = append(doc.Items, Item{Kind: "option", ID: selectionAction, Value: marshal(action)})
		} else if !bytes.Equal(item.Value, marshal(action)) {
			t.Fatalf("export %q: got %s", action, item.Value)
		}
		before := mustRead(t, db)
		plan := previewed(t, before, doc, opt)
		if action == settings.SelectionTranscribe && !slices.ContainsFunc(plan.Changes, func(c Change) bool {
			return c.Key == "option/"+selectionAction && c.Action == Remove && c.Incoming == ""
		}) {
			t.Fatalf("missing reset preview: %+v", plan.Changes)
		}
		result, err := Commit(ctx, db, plan)
		if err != nil || !result.Changed {
			t.Fatal(action, result, err)
		}
		after := mustRead(t, db)
		if got := option(after, selectionAction); got != option(source, selectionAction) {
			t.Fatalf("import %q: stored %q", action, got)
		}
		if again := previewed(t, after, doc, opt); again.Changed() || len(again.Changes) != 0 {
			t.Fatal("non-idempotent", again.Changes)
		}
		undo, err := RestorePlan(ctx, db, result.Backup, opt)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := Commit(ctx, db, undo); err != nil {
			t.Fatal(err)
		}
		if option(mustRead(t, db), selectionAction) != option(before, selectionAction) {
			t.Fatalf("undo failed for %q", action)
		}
	}
}

func TestSelectionActionWire(t *testing.T) {
	d := mustRead(t, sampleDB(t))
	src := Source{Sections: []string{Preferences}}
	const key = "option/" + selectionAction
	for local, want := range map[string]string{" REWRITE ": `"rewrite"`, "": "", "transcribe": "", "bogus": ""} {
		set(t, &d, selectionAction, local)
		doc := exported(t, d, src)
		if got := string(itemsByKey(doc)[key].Value); got != want {
			t.Fatalf("export %q: got %q, want %q", local, got, want)
		}
	}
	set(t, &d, selectionAction, "rewrite")
	doc := exported(t, d, src)
	set(t, &d, "version", 6)
	if _, ok := itemsByKey(exported(t, d, src))[key]; ok {
		t.Fatal("v6 exported selectionAction")
	}
	p := previewed(t, d, doc, Options{Sections: src.Sections})
	if !slices.ContainsFunc(p.Changes, func(c Change) bool {
		return c.Key == key && c.Action == Skip && c.Reason == "requires-newer-version"
	}) {
		t.Fatalf("v6 import: %+v", p.Changes)
	}
	for value, want := range map[string]string{"": "", "rewrite": `"rewrite"`} {
		doc.Items = []Item{{Kind: "option", ID: selectionAction, Value: marshal(value)}}
		selected, err := Select(doc, src)
		if err != nil {
			t.Fatal(err)
		}
		if got := string(itemsByKey(selected)[key].Value); got != want {
			t.Fatalf("select %q: got %q, want %q", value, got, want)
		}
	}
	for _, value := range []any{"bogus", " Rewrite ", "transcribe", 123, nil} {
		doc.Items = []Item{{Kind: "option", ID: selectionAction, Value: marshal(value)}}
		if err := doc.validate(); err == nil {
			t.Errorf("accepted %v on the wire", value)
		}
	}
}

func exampleTerm(id, word string) TermRow {
	return TermRow{Profile: "default", ID: id, Term: word, Enabled: true, Created: 100, Updated: 100}
}

func TestSelectiveOfficialAndJSONImport(t *testing.T) {
	ctx := t.Context()
	mac, win := sampleDB(t), sampleDB(t)
	edit(t, mac, func(d *Data) {
		set(t, d, rewrite, "请保留 Voxt 大小写。\n中文")
		set(t, d, meeting, "输出纪要和后续行动")
		set(t, d, "dictionary.speechContext", "中文研发例会")
		set(t, d, "general.otherLanguages", []string{"en", "zh-Hans"})
		set(t, d, "privacy.sendWindow", true)
		set(t, d, "network.proxy", "PRIVATE-PROXY")
		set(t, d, "audio.device", "PRIVATE-MIC")
		set(t, d, "models.path", "PRIVATE-PATH")
		set(t, d, "features.rewrite.asr", "qwen3-asr")
		set(t, d, "providers.llm", []settings.Provider{{ID: "deepseek", Model: "deepseek-chat", AppID: "PRIVATE-APP", Generation: settings.Generation{ExtraBodyJSON: `{"secret":"PRIVATE-TOKEN"}`}}})
		g := appctx.NewGroup("id1", "Work")
		g.Apps = []appctx.App{{BundleID: "com.PRIVATE-MAC", Name: "VS Code"}, {BundleID: "com.mac", Name: "Strange"}}
		g.URLs = []string{"*.example.com/*"}
		g.AutoKey = "Return"
		g.Prompt = "修正拼写"
		d.Docs[appctx.Key] = string(marshal(appctx.Rules{Version: 1, Groups: []appctx.Group{g}}))
		d.Docs[snippet.Key] = `{"snippets":[{"id":"a","trigger":"home address","text":"你好"}]}`
		d.Terms = []TermRow{exampleTerm("collision", "Voxt"), exampleTerm("a", "Alice")}
		d.Terms[0].Aliases = []string{"Fox", "福克斯"}
		d.Terms[0].Note = "应用名"
		d.Terms[1].Enabled = false
	})
	edit(t, win, func(d *Data) {
		set(t, d, "privacy.sendWindow", false)
		set(t, d, "localFuture.nested", 111)
		set(t, d, "audio.device", "USB")
		set(t, d, "features.rewrite.asr", "win-qwen")
		d.Terms = []TermRow{exampleTerm("collision", "Local"), exampleTerm("b", "VOXT")}
		d.Terms[1].Aliases = []string{"Vox", "fox"}
	})
	src := Source{Platform: "macos", Version: "2.2.0", Sections: Sections}
	doc := exported(t, mustRead(t, mac), src)
	raw, err := json.Marshal(doc)
	if err != nil {
		t.Fatal(err)
	}
	if bytes.Contains(raw, []byte("PRIVATE-")) || bytes.Contains(raw, []byte("autoKey")) {
		t.Fatal("local data leaked")
	}
	if !bytes.Contains(raw, []byte("deepseek-chat")) {
		t.Fatal("missing model")
	}
	dir := t.TempDir()
	library := filepath.Join(dir, "官方.voxtlibrary")
	if err := datadir.ExportSnapshot(ctx, mac, library); err != nil {
		t.Fatal(err)
	}
	libDoc, err := ReadUnencryptedFile(ctx, library, src)
	if err != nil {
		t.Fatal(err)
	}
	if libDoc.CheckSource() != nil || !bytes.Equal(marshal(libDoc.Items), marshal(doc.Items)) {
		t.Fatal("official library import diverged")
	}
	before := mustRead(t, win)
	opt := Options{Platform: "windows", Sections: Sections, Apps: []appctx.App{{BundleID: "local.id.win", Name: "Code.exe"}}}
	p := previewed(t, before, doc, opt)
	if p.blocked() || p.Count(Skip) < 2 || p.Count(Merge) != 1 {
		t.Fatalf("changes %+v", p.Changes)
	}
	if !strings.Contains(string(marshal(p.Changes)), "map-apps Strange") {
		t.Fatal("unmatched app was hidden")
	}
	if fingerprint(mustRead(t, win)) != fingerprint(before) {
		t.Fatal("preview wrote data")
	}
	result, err := Commit(ctx, win, p)
	if err != nil || !result.Changed {
		t.Fatal(result, err)
	}
	after := mustRead(t, win)
	for _, k := range []string{rewrite, meeting, "dictionary.speechContext", "general.otherLanguages"} {
		if option(after, k) != option(mustRead(t, mac), k) {
			t.Errorf("missing %s", k)
		}
	}
	for _, k := range []string{"privacy.sendWindow", "audio.device", "features.rewrite.asr", "localFuture.nested", "providers.llm"} {
		if option(after, k) != option(before, k) {
			t.Errorf("overwrote %s", k)
		}
	}
	if !strings.Contains(after.Docs[appctx.Key], "local.id.win") || strings.Contains(after.Docs[appctx.Key], "autoKey") {
		t.Error(after.Docs[appctx.Key])
	}
	if !strings.Contains(after.Docs[snippet.Key], "你好") {
		t.Fatal("lost snippet")
	}
	if len(after.Terms) != 3 {
		t.Fatal(after.Terms)
	}
	for _, w := range after.Terms {
		switch w.Term {
		case "Local":
			if w.ID != "collision" {
				t.Error(w)
			}
		case "VOXT":
			if w.ID != "b" || w.Note != "应用名" || !slices.Equal(w.Aliases, []string{"Vox", "fox", "福克斯"}) {
				t.Error(w)
			}
		case "Alice":
			if w.Enabled {
				t.Error(w)
			}
		default:
			t.Error(w)
		}
	}
	again := previewed(t, after, doc, opt)
	if again.Changed() {
		t.Fatal("non-idempotent", again.Changes)
	}
	edit(t, win, func(d *Data) { set(t, d, "audio.device", "NewMic") })
	undo, err := RestorePlan(ctx, win, result.Backup, Options{})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Commit(ctx, win, undo); err != nil {
		t.Fatal(err)
	}
	got := mustRead(t, win)
	if option(got, "audio.device") != `"NewMic"` || option(got, rewrite) != "" || len(got.Terms) != 2 {
		t.Fatal("undo rolled back local environment or failed")
	}
}

func TestConflictAndHistoryGuard(t *testing.T) {
	ctx := t.Context()
	db := sampleDB(t)
	edit(t, db, func(d *Data) {
		set(t, d, rewrite, "mine")
		d.Terms = []TermRow{exampleTerm("x", "A")}
		d.Terms[0].Note = "left"
	})
	d := mustRead(t, db)
	r := d.Clone()
	r.Terms[0].Note = "right"
	set(t, &r, rewrite, "theirs")
	doc := exported(t, r, Source{})
	p := previewed(t, d, doc, Options{})
	if p.Count(Conflict) != 2 {
		t.Fatal(p.Changes)
	}
	if _, err := Commit(ctx, db, p); !errors.Is(err, ErrConflict) {
		t.Fatal(err)
	}
	opt := Options{Choices: map[string]string{"term/default/x": Local, "option/" + rewrite: Remote}}
	p = previewed(t, d, doc, opt)
	edit(t, db, func(d *Data) { set(t, d, rewrite, "newer") })
	if _, err := Commit(ctx, db, p); !errors.Is(err, sqlitestore.ErrChanged) {
		t.Fatal(err)
	}
	if h, err := History(db); err != nil || len(h) != 0 {
		t.Fatal(h, err)
	}
	p = previewed(t, mustRead(t, db), doc, opt)
	set(t, &p.After, "privacy.sendWindow", true)
	if _, err := Commit(ctx, db, p); !errors.Is(err, ErrStale) {
		t.Fatal(err)
	}
	for j := range 12 {
		set(t, &r, rewrite, fmt.Sprintf("sensitive-%d", j))
		p = previewed(t, mustRead(t, db), exported(t, r, Source{}), opt)
		if _, err := Commit(ctx, db, p); err != nil {
			t.Fatal(err)
		}
	}
	h, err := History(db)
	if err != nil || len(h) != MaxVersions {
		t.Fatal(h, err)
	}
	if mustRead(t, db).Terms[0].Note != "left" {
		t.Fatal("wrong note")
	}
	path := filepath.Join(stateDir(db), h[0].ID)
	enc, err := os.ReadFile(path)
	if err != nil || bytes.Contains(enc, []byte("sensitive-")) {
		t.Fatal(err)
	}
	enc[len(enc)-1] ^= 42
	if err := os.WriteFile(path, enc, 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := RestorePlan(ctx, db, h[0].ID, Options{}); !errors.Is(err, ErrPassword) {
		t.Fatal(err)
	}
	if _, err := RestorePlan(ctx, db, "../fake.undo", Options{}); err == nil {
		t.Fatal("unsafe path accepted")
	}
	cancelled, stop := context.WithCancel(ctx)
	stop()
	if _, err := Read(cancelled, db); err == nil {
		t.Fatal("ignored cancellation")
	}
}

func TestProtocolAuthentication(t *testing.T) {
	r := mustRead(t, sampleDB(t))
	set(t, &r, rewrite, "秘密信息")
	doc := exported(t, r, Source{})
	password := []byte("password你好")
	buf, err := Encode(doc, password)
	if err != nil || bytes.Contains(buf, []byte("秘密信息")) {
		t.Fatal(err)
	}
	got, err := Decode(buf, password)
	if err != nil || !bytes.Equal(marshal(doc), marshal(got)) {
		t.Fatal(err)
	}
	if _, err := Decode(buf, []byte("incorrect")); !errors.Is(err, ErrPassword) {
		t.Fatal(err)
	}
	buf[len(buf)-1] ^= 1
	if _, err := Decode(buf, password); !errors.Is(err, ErrPassword) {
		t.Fatal(err)
	}
	for _, invalid := range []string{"short", "         ", "password\nsecond line", "password\x00"} {
		if _, err := Encode(doc, []byte(invalid)); !errors.Is(err, ErrPassword) {
			t.Fatal("accepted an invalid password", err)
		}
	}
	raw := marshal(doc)
	for _, extra := range []string{`"formatVersion":1,`, `"unknown":true,`} {
		if _, err := decodeDocument(append([]byte("{"+extra), raw[1:]...)); err == nil {
			t.Error("accepted", extra)
		}
	}
	for _, it := range []Item{
		{Kind: "option", ID: "privacy.sendWindow", Value: marshal(true)},
		{Kind: "option", ID: rewrite, Value: marshal(true)},
		{Kind: "option", ID: rewrite, Value: json.RawMessage("null")},
		{Kind: "rule", ID: "x", Value: json.RawMessage(`{"name":"X","autoKey":"Return"}`)},
		{Kind: "provider", ID: "llm.deepseek", Value: marshal(settings.Provider{ID: "deepseek", Endpoint: "https://secret@example.com/"})},
		{Kind: "provider", ID: "llm.deepseek", Value: marshal(settings.Provider{ID: "deepseek", Endpoint: "https://example.com/?token=private"})},
	} {
		bad := doc
		bad.Sections = Sections
		bad.Items = []Item{it}
		if _, err := decodeDocument(marshal(bad)); err == nil {
			t.Error("bad record accepted", it.Key())
		}
	}
}
