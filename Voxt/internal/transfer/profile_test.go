package transfer

import (
	"errors"
	"slices"
	"strings"
	"testing"
)

func addWork(t *testing.T, db string) {
	t.Helper()
	edit(t, db, func(d *Data) {
		d.Profiles = append(d.Profiles, ProfileRow{ID: "work", Name: "Work"})
		x := exampleTerm("first", "Orchid")
		x.Profile = "work"
		d.Terms = append(d.Terms, x)
	})
}

func workID(t *testing.T, d Data) string {
	t.Helper()
	for _, g := range d.Profiles {
		if g.Name == "Work" {
			return g.ID
		}
	}
	t.Fatal("missing Work dictionary")
	return ""
}

func addedWhileOffline(t *testing.T, db string) {
	t.Helper()
	edit(t, db, func(d *Data) {
		x := exampleTerm("new", "Iris")
		x.Profile = workID(t, *d)
		d.Terms = append(d.Terms, x)
	})
}

func TestProfileDeleteAndOfflineAddition(t *testing.T) {
	for _, choice := range []string{Local, Remote} {
		t.Run(choice, func(t *testing.T) {
			p := devices(t)
			p.req.Options.Sections = []string{Dictionary}
			addWork(t, p.a)
			p.run(t, p.a)
			p.run(t, p.b)
			edit(t, p.a, func(d *Data) {
				d.Profiles = slices.DeleteFunc(d.Profiles, func(g ProfileRow) bool { return g.ID == "work" })
				d.Terms = nil
			})
			addedWhileOffline(t, p.b)
			p.run(t, p.a)
			before := fingerprint(mustRead(t, p.b))
			r, err := Sync(t.Context(), p.b, p.req)
			if !errors.Is(err, ErrConflict) || r.Plan.Count(Conflict) != 1 || before != fingerprint(mustRead(t, p.b)) {
				t.Fatal("delete/edit did not suspend", err, r.Changes)
			}
			conflict := slices.IndexFunc(r.Changes, func(c Change) bool { return c.Action == Conflict })
			c := r.Changes[conflict]
			if c.Current != "Iris" || c.Incoming != "" || !strings.HasPrefix(c.Key, "profile/") {
				t.Fatal(c)
			}
			p.run(t, p.b, func(req *SyncRequest) { req.Options.Choices = map[string]string{c.Key: choice}; req.Expect = r.Token })
			p.run(t, p.a)
			p.run(t, p.b)
			for _, db := range []string{p.a, p.b} {
				d := mustRead(t, db)
				if choice == Remote {
					if len(d.Terms) != 0 || len(d.Profiles) != 1 {
						t.Fatal("did not delete", d.Terms, d.Profiles)
					}
				} else if len(d.Terms) != 1 || d.Terms[0].Term != "Iris" || d.Terms[0].Profile != workID(t, d) || len(d.Profiles) != 2 {
					t.Fatal("orphan or lost term", d.Terms, d.Profiles)
				}
			}
		})
	}
}

func TestProfileRenameWhilePeerAddsWord(t *testing.T) {
	p := devices(t)
	p.req.Options.Sections = []string{Dictionary}
	addWork(t, p.a)
	p.run(t, p.a)
	p.run(t, p.b)
	addedWhileOffline(t, p.b)
	edit(t, p.a, func(d *Data) {
		for n, g := range d.Profiles {
			if g.ID == "work" {
				d.Profiles[n].Name = "Flowers"
			}
		}
	})
	p.run(t, p.a)
	p.run(t, p.b)
	p.run(t, p.a)
	p.run(t, p.b)
	for _, db := range []string{p.a, p.b} {
		d := mustRead(t, db)
		if len(d.Terms) != 2 || len(d.Profiles) != 2 {
			t.Fatal("rename duplicated or lost records", d.Terms, d.Profiles)
		}
		g := slices.IndexFunc(d.Profiles, func(g ProfileRow) bool { return g.Name == "Flowers" })
		if g < 0 || d.Terms[0].Profile != d.Profiles[g].ID || d.Terms[1].Profile != d.Profiles[g].ID {
			t.Fatal("wrong group")
		}
	}
}

func TestOlderDictionaryChoiceAndView(t *testing.T) {
	r := sampleDB(t)
	addWork(t, r)
	d := mustRead(t, r)
	doc := exported(t, d, Source{Sections: []string{Dictionary}})
	old := Data{Version: 7, Docs: map[string]string{"settings:app": `{"version":4}`}, Profiles: []ProfileRow{{ID: "default", Name: "Default", Active: true}}}
	if _, err := Preview(old, doc, Options{}); !errors.Is(err, ErrProfile) {
		t.Fatal("missing dictionary choice", err)
	}
	p := previewed(t, old, doc, Options{Profile: "Work"})
	if len(p.After.Terms) != 1 || p.After.Terms[0].Profile != "default" || p.After.Terms[0].Term != "Orchid" {
		t.Fatal(p.After.Terms)
	}
	legacy := exported(t, p.After, Source{Sections: []string{Dictionary}})
	projectProfile(&legacy, "Work")
	if err := legacy.validate(); err != nil || len(legacy.Items) != 2 || legacy.Items[1].Profile != "Work" {
		t.Fatal("legacy projection", err)
	}
	filtered, err := Select(doc, Source{Sections: []string{Dictionary}, Profile: "Work"})
	if err != nil || len(filtered.Items) != 2 || !slices.Equal(filtered.ProfileNames(), []string{"Work"}) {
		t.Fatal(filtered, err)
	}
}
