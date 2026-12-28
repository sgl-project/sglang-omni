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

func TestReceiveOnlyFollowsAcceptedSourceUntilLocalEdit(t *testing.T) {
	p := devices(t)
	p.req.Options.Sections = []string{Prompts}
	send := func(r *SyncRequest) { r.Mode = Send }
	recv := func(r *SyncRequest) { r.Mode = Receive }
	changeText(t, p.a, rewrite, "first")
	changeText(t, p.b, rewrite, "mine")
	changeText(t, p.a, meeting, "会议")
	changeText(t, p.b, meeting, "会议")
	p.run(t, p.a, send)
	p.run(t, p.b, recv, func(r *SyncRequest) { r.Options.Policy = Remote })
	edit(t, p.a, func(d *Data) {
		set(t, d, rewrite, "second")
		doc := d.Docs[settings.Key]
		d.Docs[settings.Key] = strings.ReplaceAll(doc, "会议", `\u4f1a\u8bae`)
	})
	p.run(t, p.a, send)
	r := p.run(t, p.b, recv)
	if r.Published || len(r.Changes) != 1 || r.Changes[0].Key != "option/"+rewrite {
		t.Fatal(r.Changes, r.Published)
	}
	mustHave(t, p.b, rewrite, "second")
	changeText(t, p.a, meeting, "updated")
	p.run(t, p.a, send)
	p.run(t, p.b, recv)
	mustHave(t, p.b, meeting, "updated")
	changeText(t, p.b, rewrite, "my edit")
	p.run(t, p.b, recv)
	changeText(t, p.a, rewrite, "remote edit")
	p.run(t, p.a, send)
	req := p.req
	recv(&req)
	if report, err := Sync(t.Context(), p.b, req); !errors.Is(err, ErrConflict) || report.Plan.Count(Conflict) != 1 {
		t.Fatal("lost a concurrent local edit", err, report.Changes)
	}
	mustHave(t, p.b, rewrite, "my edit")
}

func TestEquivalentJSONDoesNotCreateARevision(t *testing.T) {
	p := devices(t)
	changeText(t, p.a, meeting, "会议")
	r := p.run(t, p.a)
	file := filepath.Join(p.folder, r.DeviceID+extension)
	first, err := os.ReadFile(file)
	if err != nil {
		t.Fatal(err)
	}
	edit(t, p.a, func(d *Data) {
		d.Docs[settings.Key] = strings.ReplaceAll(d.Docs[settings.Key], "会议", `\u4f1a\u8bae`)
	})
	result := p.run(t, p.a)
	current, err := os.ReadFile(file)
	if err != nil || result.Published || !bytes.Equal(current, first) {
		t.Fatal("equivalent JSON republished", err)
	}
}

func TestIgnoredDeviceAndResume(t *testing.T) {
	p := devices(t)
	changeText(t, p.a, rewrite, "before")
	source := p.run(t, p.a)
	recv := func(r *SyncRequest) { r.Mode = Receive }
	p.run(t, p.b, recv)
	changeText(t, p.a, rewrite, "new")
	p.run(t, p.a)
	result := p.run(t, p.b, recv, func(r *SyncRequest) { r.Ignored = []string{source.DeviceID} })
	if result.Changed || len(result.Devices) != 1 || !result.Devices[0].Ignored {
		t.Fatal("ignored file applied")
	}
	mustHave(t, p.b, rewrite, "before")
	p.run(t, p.b, recv)
	mustHave(t, p.b, rewrite, "new")
}

func TestRecoveryStageCommittedOrDiscarded(t *testing.T) {
	p := devices(t)
	r := p.run(t, p.a)
	folder, err := checkedFolder(p.a, p.folder)
	if err != nil {
		t.Fatal(err)
	}
	file := "sync-" + digest([]byte(folder))[:24]
	inject := func(matches bool) {
		t.Helper()
		if err := locked(p.a, func(dir string, key []byte) error {
			var s syncState
			if err := loadPrivate(dir, file, key, &s); err != nil {
				return err
			}
			s.Counter += 10
			if !matches {
				s.LastConfig.Docs[settings.Key] = `{"version":8,"features":{"rewrite":{"prompt":"uncommitted"}}}`
			}
			return savePrivate(dir, file+".next", key, s)
		}); err != nil {
			t.Fatal(err)
		}
	}
	inject(false)
	if result := p.run(t, p.a); result.Revision != r.Revision || result.Changed {
		t.Fatal("adopted a state without a database commit", result.Revision)
	}
	inject(true)
	if result := p.run(t, p.a); result.Revision != r.Revision+10 || result.Changed {
		t.Fatal("a committed state was lost", result.Revision)
	}
	if _, err := os.Stat(filepath.Join(stateDir(p.a), file+".next")); !errors.Is(err, os.ErrNotExist) {
		t.Fatal(err)
	}
	if err := os.Remove(filepath.Join(p.folder, r.DeviceID+extension)); err != nil {
		t.Fatal(err)
	}
	if result := p.run(t, p.a); !result.Published || result.Changed {
		t.Fatal("could not recover a missing upload")
	}
}

func TestRestoreReviewsDeletionAndAddress(t *testing.T) {
	db := sampleDB(t)
	before := settings.Provider{ID: "deepseek", Model: "original", Endpoint: "https://old.example/v1"}
	before.Generation.ExtraBodyJSON = `{"local":"original"}`
	edit(t, db, func(d *Data) { set(t, d, "providers.llm", []settings.Provider{before}); set(t, d, rewrite, "prior") })
	live := mustRead(t, db)
	data := live.Clone()
	data.Terms = []TermRow{exampleTerm("x", "Added")}
	set(t, &data, rewrite, "new")
	other := before
	other.Endpoint = "https://new.example/v1"
	set(t, &data, "providers.llm", []settings.Provider{other})
	sections := []string{Prompts, Dictionary, Services}
	plan := previewed(t, live, exported(t, data, Source{Sections: sections}), Options{
		Policy: Remote, Sections: sections, Vacant: func(string) bool { return true },
		Approved: map[string]string{"llm.deepseek": other.Endpoint},
	})
	result, err := Commit(t.Context(), db, plan)
	if err != nil {
		t.Fatal(err)
	}
	other.Generation.ExtraBodyJSON = `{"local":"latest"}`
	edit(t, db, func(d *Data) { set(t, d, "providers.llm", []settings.Provider{other}) })
	undo := func(opts Options) Plan {
		t.Helper()
		p, err := RestorePlan(t.Context(), db, result.Backup, opts)
		if err != nil {
			t.Fatal(err)
		}
		return p
	}
	review := undo(Options{})
	if review.Count(Remove) != 1 || review.Count(Update) != 1 || review.Count(Skip) != 1 || !slices.ContainsFunc(review.Changes, func(c Change) bool { return c.Reason == "confirm-endpoint" && c.Endpoint == before.Endpoint }) {
		t.Fatal("incomplete restore review", review.Changes)
	}
	if strings.Contains(string(marshal(review)), "latest") {
		t.Fatal("private settings appeared in review")
	}
	opts := Options{Approved: map[string]string{"llm.deepseek": before.Endpoint}, Vacant: func(string) bool { return false }}
	if p := undo(opts); p.Count(Skip) != 1 || !strings.Contains(option(p.After, "providers.llm"), "new.example") {
		t.Fatal(p.Changes)
	}
	opts.Vacant = func(string) bool { return true }
	p := undo(opts)
	if _, err := Commit(t.Context(), db, p); err != nil {
		t.Fatal(err)
	}
	got := mustRead(t, db)
	if len(got.Terms) != 0 || !strings.Contains(option(got, "providers.llm"), "old.example") || !strings.Contains(option(got, "providers.llm"), "latest") {
		t.Fatal("local provider settings were rolled back")
	}
}

func TestRenameThenReuseOriginalName(t *testing.T) {
	p := devices(t)
	p.req.Options.Sections = []string{Dictionary}
	edit(t, p.a, func(d *Data) { d.Terms = []TermRow{exampleTerm("z", "Lily")}; d.Terms[0].Note = "original" })
	p.run(t, p.a)
	p.run(t, p.b)
	p.run(t, p.a)
	before := mustRead(t, p.b).Terms[0].ID
	edit(t, p.a, func(d *Data) {
		d.Terms[0].Term = "Lily Rose"
		row := exampleTerm("a", "Lily")
		row.Note = "new"
		d.Terms = append(d.Terms, row)
	})
	p.run(t, p.a)
	p.run(t, p.b)
	p.run(t, p.a)
	p.run(t, p.b)
	for _, db := range []string{p.a, p.b} {
		d := mustRead(t, db)
		if len(d.Terms) != 2 {
			t.Fatal(d.Terms)
		}
		check := map[string]string{}
		for _, term := range d.Terms {
			check[term.Term] = term.Note
			if db == p.b && term.Term == "Lily Rose" && term.ID != before {
				t.Fatal("lost the original binding")
			}
		}
		if check["Lily"] != "new" || check["Lily Rose"] != "original" {
			t.Fatal(check)
		}
		if r := p.run(t, db); r.Published || r.Changed {
			t.Fatal("did not converge")
		}
	}
}
func TestSyncFinalReviewIsBoundToOutcome(t *testing.T) {
	p := devices(t)
	changeText(t, p.a, rewrite, "remote A")
	changeText(t, p.b, rewrite, "local B")
	p.run(t, p.a)
	req := p.req
	req.Mode = Receive
	req.Options.Policy = Remote
	req.PreviewOnly = true
	review, err := Sync(t.Context(), p.b, req)
	if err != nil || review.Plan.Token == "" {
		t.Fatal(err)
	}
	req.Review = review.Plan.Token
	req.Options.Policy = Local
	req.PreviewOnly = false
	if _, err = Sync(t.Context(), p.b, req); !errors.Is(err, ErrStale) {
		t.Fatal("accepted a different result", err)
	}
	mustHave(t, p.b, rewrite, "local B")
	req.Options.Policy = Remote
	if _, err = Sync(t.Context(), p.b, req); err != nil {
		t.Fatal(err)
	}
	mustHave(t, p.b, rewrite, "remote A")
}
func TestNoChangeCommitCannotRevertLiveCache(t *testing.T) {
	db := sampleDB(t)
	current := mustRead(t, db)
	noChange := previewed(t, current, exported(t, current, Source{}), Options{})
	if noChange.Changed() {
		t.Fatal("unexpected changes", noChange.Changes)
	}
	changeText(t, db, rewrite, "later")
	if _, err := Commit(t.Context(), db, noChange); !errors.Is(err, ErrStale) {
		t.Fatal("stale no-op accepted", err)
	}
	mustHave(t, db, rewrite, "later")
}
