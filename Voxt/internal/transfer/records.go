package transfer

import (
	"encoding/json"
	"slices"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/appctx"
	"github.com/sgl-project/sglang-omni/Voxt/internal/dict"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

func (b *builder) profile(i, prev Item, c *Change) string {
	d := &b.l.data
	name := as[string](i.Value)
	id := prev.ID
	if d.Version < 11 {
		id = "default"
		c.Action = ""
		if fold(name) != fold(b.names[id]) {
			c.Action = Merge
			c.Reason = "single-dictionary"
		}
	} else if id == "" {
		id = b.id(i)
		d.Profiles = append(d.Profiles, ProfileRow{ID: id, Name: name})
	} else if b.sync && b.names[id] != name {
		for n, p := range d.Profiles {
			if p.ID != id && fold(p.Name) == fold(name) {
				return stop(c, Conflict, "name-taken")
			}
			if p.ID == id {
				d.Profiles[n].Name = name
			}
		}
	} else {
		c.Action = ""
		name = b.names[id]
	}
	b.names[id] = name
	b.profiles[i.ID] = id
	key := "profile/" + id
	b.items[key] = Item{Kind: "profile", ID: id, Value: marshal(name)}
	return key
}

func aliasesTogether(term string, lists ...[]string) []string {
	seen := map[string]bool{fold(term): true}
	var out []string
	for _, list := range lists {
		for _, v := range list {
			k := fold(v)
			if k != "" && !seen[k] {
				seen[k] = true
				out = append(out, v)
			}
		}
	}
	return out
}

func (b *builder) term(i, prev Item, c *Change) string {
	pid, _, _ := strings.Cut(i.ID, "/")
	p := b.profiles[pid]
	if p == "" {
		return stop(c, Skip, "unmatched-dictionary")
	}
	incoming := as[word](i.Value)
	if dict.Check(store.Term{Term: incoming.Term}) != nil {
		return stop(c, Skip, "invalid-term")
	}
	d := &b.l.data
	row := TermRow{Profile: p, Created: b.created, Updated: b.created}
	idx := -1
	if prev.Kind != "" {
		n, ok := b.terms[prev.ID]
		if !ok {
			return stop(c, Skip, "unmatched-term")
		}
		idx = n
		row = d.Terms[idx]
		if !b.sync {
			if row.Note != "" && incoming.Note != "" && row.Note != incoming.Note && b.needsChoice(i, prev, c, "different-notes") {
				return ""
			}
			if row.Enabled != incoming.Enabled && b.needsChoice(i, prev, c, "different-status") {
				return ""
			}
			incoming.Term = row.Term
			incoming.Aliases = aliasesTogether(row.Term, row.Aliases, incoming.Aliases)
			if incoming.Note == "" {
				incoming.Note = row.Note
			}
			c.Action = Merge
		}
		if incoming.Term == row.Term && slices.Equal(incoming.Aliases, row.Aliases) && incoming.Note == row.Note && incoming.Enabled == row.Enabled {
			c.Action = ""
			return prev.Key()
		}
	} else {
		row.ID = b.id(i)
		incoming.Aliases = aliasesTogether(incoming.Term, incoming.Aliases)
	}
	if len(incoming.Aliases) > dict.MaxAliases {
		return stop(c, Skip, "alias-limit")
	}
	row.Updated = b.created
	row.Term, row.Aliases, row.Note, row.Enabled = incoming.Term, incoming.Aliases, incoming.Note, incoming.Enabled
	if idx < 0 {
		idx = len(d.Terms)
		d.Terms = append(d.Terms, row)
	} else {
		d.Terms[idx] = row
	}
	id := row.Profile + "/" + row.ID
	b.terms[id] = idx
	b.items["term/"+id] = Item{Kind: "term", ID: id, Profile: b.names[row.Profile], Value: marshal(incoming)}
	return "term/" + id
}

func (b *builder) phrase(i, prev Item, c *Change) string {
	if b.l.data.Version < 13 {
		return stop(c, Skip, "requires-newer-version")
	}
	if b.needsChoice(i, prev, c, "different-snippet") {
		return ""
	}
	s := as[phrase](i.Value)
	n := objectAt(b.l.snippets, prev.ID)
	id := prev.ID
	if n < 0 {
		id = b.id(i)
		n = len(b.l.snippets)
		b.l.snippets = append(b.l.snippets, object{"id": marshal(id)})
	}
	row := b.l.snippets[n]
	setMember(row, "trigger", s.Trigger)
	setMember(row, "text", s.Text)
	b.l.snippetsDirty = true
	i.ID = id
	b.items[i.Key()] = i
	return i.Key()
}

func appName(name string) string {
	s := strings.TrimSuffix(strings.TrimSuffix(fold(name), ".app"), ".exe")
	switch s {
	case "wechat", "weixin", "微信":
		return "wechat"
	case "code", "vs code", "visual studio code":
		return "visual studio code"
	case "chrome", "google chrome":
		return "google chrome"
	case "winword", "microsoft word", "word":
		return "microsoft word"
	}
	return s
}

func (b *builder) findApp(name string) (appctx.App, bool) {
	if a, ok := b.opt.MapApps[name]; ok && a.BundleID != "" {
		return a, true
	}
	var result appctx.App
	for _, app := range b.opt.Apps {
		if appName(app.Name) != appName(name) || app.BundleID == "" {
			continue
		}
		if result.BundleID != "" && app.BundleID != result.BundleID {
			return appctx.App{}, false
		}
		result = app
	}
	return result, result.BundleID != ""
}

func (b *builder) group(i, prev Item, c *Change) string {
	s := as[scene](i.Value)
	if prev.Kind != "" {
		old := as[scene](prev.Value)
		if old.Prompt != "" && s.Prompt != old.Prompt && b.needsChoice(i, prev, c, "different-rule") {
			return ""
		}
		if !b.sync {
			for _, u := range old.URLs {
				if !slices.Contains(s.URLs, u) {
					s.URLs = append(s.URLs, u)
				}
			}
		}
	}
	n := objectAt(b.l.groups, prev.ID)
	id := prev.ID
	if n < 0 {
		id = b.id(i)
		n = len(b.l.groups)
		b.l.groups = append(b.l.groups, object{"id": marshal(id)})
	}
	row := b.l.groups[n]
	before := marshal(row)
	apps := as[[]appctx.App](row["apps"])
	initial := len(apps)
	var unresolved []string
	for _, name := range s.Apps {
		if slices.ContainsFunc(apps, func(a appctx.App) bool { return appName(a.Name) == appName(name) }) {
			continue
		}
		a, ok := b.findApp(name)
		if !ok {
			unresolved = append(unresolved, name)
			continue
		}
		if !slices.ContainsFunc(apps, func(o appctx.App) bool { return o.BundleID == a.BundleID }) {
			apps = append(apps, a)
		}
	}
	if len(unresolved) > 0 {
		c.Reason = "map-apps " + strings.Join(unresolved, " · ")
	}
	// Never add, replace or enable an automatic key press from another device.
	if as[string](row["autoKey"]) != "" && (!as[bool](row["enabled"]) && s.Enabled || !same(i, prev)) {
		return stop(c, Skip, "local-auto-key")
	}
	if b.l.version < 6 && s.Cleanup != "" {
		c.Reason = strings.TrimSpace("newer-cleanup " + c.Reason)
	} else if s.Cleanup != "" || len(row["transcribeCleanup"]) > 0 {
		setMember(row, "transcribeCleanup", s.Cleanup)
	}
	setMember(row, "name", s.Name)
	setMember(row, "enabled", s.Enabled)
	if s.Prompt != "" || len(row["prompt"]) > 0 {
		setMember(row, "prompt", s.Prompt)
	}
	for k, v := range as[object](marshal(s.Features)) {
		put(row, "features."+k, v)
	}
	if len(apps) > initial {
		// Keep future per-app fields and any local platform metadata.
		rows := as[[]json.RawMessage](row["apps"])
		for _, a := range apps[initial:] {
			rows = append(rows, marshal(a))
		}
		setMember(row, "apps", rows)
	}
	// The rule keeps its addresses as written when the file has the same ones without a query or a fragment.
	if (len(s.URLs) > 0 || len(row["urls"]) > 0) && !slices.Equal(fileAddresses(as[[]string](row["urls"])), s.URLs) {
		setMember(row, "urls", s.URLs)
	}
	// The same rule with its members in another order is not a change (the app saves features in its own order).
	if equalValue(before, marshal(row)) {
		if c.Reason == "" {
			c.Action = ""
		} else {
			c.Action = Keep
		}
	} else {
		b.l.groupsDirty = true
	}
	i.ID = id
	b.items[i.Key()] = i
	return i.Key()
}

func (b *builder) provider(i Item, c *Change) string {
	ns, id, _ := strings.Cut(i.ID, ".")
	path := "providers." + ns
	list := as[[]object](get(b.l.root, path))
	n := objectAt(list, id)
	p := as[settings.Provider](i.Value)
	dest := endpoint(ns, p)
	c.Endpoint = dest
	var old settings.Provider
	if n >= 0 {
		old = as[settings.Provider](marshal(list[n]))
	}
	if n < 0 || endpoint(ns, old) != dest || p.APIFormat != old.APIFormat {
		if b.opt.Approved[i.ID] != dest {
			return stop(c, Skip, "confirm-endpoint")
		}
		if b.opt.Vacant == nil || !b.opt.Vacant(i.ID) {
			return stop(c, Skip, "credential-bound")
		}
		b.plan.recheck = append(b.plan.recheck, i.ID)
		c.Reason = "setup-required"
	}
	if n < 0 {
		n = len(list)
		list = append(list, object{"id": marshal(id)})
	}
	o := list[n]
	setMember(o, "endpoint", p.Endpoint)
	setMember(o, "model", p.Model)
	setMember(o, "apiFormat", p.APIFormat)
	setMember(o, "recognitionPrompt", p.RecognitionPrompt)
	// Preserve the local App ID, schema, advanced JSON and future fields.
	gen := as[object](o["generation"])
	if gen == nil {
		gen = object{}
	}
	for k := range as[object](marshal(old.Generation)) {
		if k == "extraBodyJSON" || k == "jsonSchema" || k == "responseFormat" && old.Generation.JSONSchema != "" {
			continue
		}
		delete(gen, k)
	}
	for k, v := range as[object](marshal(p.Generation)) {
		if k == "responseFormat" && old.Generation.JSONSchema != "" {
			continue
		}
		gen[k] = v
	}
	if len(gen) > 0 {
		setMember(o, "generation", gen)
	} else {
		delete(o, "generation")
	}
	b.l.set(path, marshal(list))
	return i.Key()
}
