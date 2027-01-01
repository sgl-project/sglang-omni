package transfer

import (
	"bytes"
	"maps"
	"slices"

	"github.com/sgl-project/sglang-omni/Voxt/internal/appctx"
	"github.com/sgl-project/sglang-omni/Voxt/internal/snippet"
)

func equalValue(a, b []byte) bool {
	return bytes.Equal(a, b) || bytes.Equal(comparableValue(a), comparableValue(b))
}

func (b *builder) keepLater(section, kind, id string) {
	b.plan.Changes = append(b.plan.Changes, Change{
		Key: kind + "/" + id, Section: section, Label: id, Action: Skip, Reason: "edited-later",
	})
}

func (b *builder) undoChanges(src, applied *local) {
	has := func(section string) bool { return slices.Contains(b.opt.Sections, section) }
	for _, k := range slices.Sorted(maps.Keys(fields)) {
		f := fields[k]
		if f.min > src.version || !has(f.section) {
			continue
		}
		old, written, live := src.optionValue(k), applied.optionValue(k), b.l.optionValue(k)
		if equalValue(old, written) || equalValue(old, live) {
			continue
		}
		if !equalValue(written, live) {
			b.keepLater(f.section, "option", k)
			continue
		}
		b.l.set(k, get(src.root, k)) // Restore an omitted switch as omitted.
	}
	if has(Shortcuts) {
		// Bindings are one unit. Restoring half a set can create a collision.
		matches := func(x, y *local) bool {
			for _, k := range keyPaths {
				if !equalValue(get(x.root, k), get(y.root, k)) {
					return false
				}
			}
			return true
		}
		if !matches(src, applied) && !matches(src, b.l) {
			if matches(applied, b.l) {
				for _, k := range keyPaths {
					b.l.set(k, get(src.root, k))
				}
			} else {
				b.keepLater(Shortcuts, "keys", "features")
			}
		}
	}
	if has(Services) {
		b.restoreServices(src, applied)
	}
	if has(Dictionary) {
		b.undoDictionary(src.data, applied.data)
	}
	if has(Rules) {
		b.l.groups, b.l.groupsDirty = b.undoObjects(src, applied, appctx.Key, "rule", "name", src.groups, applied.groups, b.l.groups)
	}
	if has(Snippets) {
		b.l.snippets, b.l.snippetsDirty = b.undoObjects(src, applied, snippet.Key, "snippet", "trigger", src.snippets, applied.snippets, b.l.snippets)
	}
}

// Preserve untouched rows and their current order. A reversal must never
// reuse a name now occupied by another row or erase a later deletion.
type undoRows[T any] struct {
	id, name  func(T) string
	canRemove func(T) bool
	skip      func(string)
}

func (r undoRows[T]) merge(before, after, live []T) ([]T, bool) {
	old, written := make(map[string]T, len(before)), make(map[string]T, len(after))
	seen := map[string]bool{}
	names := map[string]int{}
	for _, row := range before {
		old[r.id(row)] = row
	}
	for _, row := range after {
		written[r.id(row)] = row
	}
	for _, row := range live {
		names[r.name(row)]++
	}
	result := make([]T, 0, len(live))
	changed := false
	for _, row := range live {
		id := r.id(row)
		seen[id] = true
		prev, existed := old[id]
		next, applied := written[id]
		untouched := existed == applied && (!existed || equalValue(marshal(prev), marshal(next)))
		if untouched || (existed && equalValue(marshal(row), marshal(prev))) {
			result = append(result, row)
			continue
		}
		newer := !applied || !equalValue(marshal(row), marshal(next))
		inUse := !existed && r.canRemove != nil && !r.canRemove(row)
		collision := existed && r.name(prev) != r.name(row) && names[r.name(prev)] != 0
		if newer || inUse || collision {
			r.skip(id)
			result = append(result, row)
			continue
		}
		changed = true
		names[r.name(row)]--
		if existed {
			result = append(result, prev)
			names[r.name(prev)]++
		}
	}
	for _, row := range before {
		id := r.id(row)
		if seen[id] {
			continue
		}
		if next, ok := written[id]; ok {
			if !equalValue(marshal(row), marshal(next)) {
				r.skip(id)
			}
			continue
		}
		if names[r.name(row)] > 0 {
			r.skip(id)
			continue
		}
		names[r.name(row)]++
		result = append(result, row)
		changed = true
	}
	if !changed {
		return live, false
	}
	return result, true
}

func (b *builder) undoObjects(src, applied *local, doc, kind, label string, before, after, live []object) ([]object, bool) {
	prev, written, now := src.data.Docs[doc], applied.data.Docs[doc], b.l.data.Docs[doc]
	if prev == written {
		return live, false
	}
	if now == written {
		// Preserve an absent document and its original representation.
		if prev == "" {
			delete(b.l.data.Docs, doc)
		} else {
			b.l.data.Docs[doc] = prev
		}
		return before, false
	}
	r := undoRows[object]{
		id:   func(o object) string { return as[string](o["id"]) },
		name: func(o object) string { return fold(as[string](o[label])) },
		skip: func(id string) { b.keepLater(Item{Kind: kind}.Section(), kind, id) },
	}
	return r.merge(before, after, live)
}

func (b *builder) undoDictionary(before, after Data) {
	d := &b.l.data
	// SQLite reads zero aliases as [] even if the transfer supplied nil.
	for _, rows := range [][]TermRow{before.Terms, after.Terms, d.Terms} {
		for i := range rows {
			if len(rows[i].Aliases) == 0 {
				rows[i].Aliases = nil
			}
		}
	}
	terms := undoRows[TermRow]{
		id:   func(t TermRow) string { return t.Profile + "/" + t.ID },
		name: func(t TermRow) string { return t.Profile + "/" + fold(t.Term) },
		skip: func(id string) { b.keepLater(Dictionary, "term", id) },
	}
	merged, _ := terms.merge(before.Terms, after.Terms, d.Terms)
	used := map[string]bool{}
	for _, t := range merged {
		used[t.Profile] = true
	}
	profiles := undoRows[ProfileRow]{
		id:        func(p ProfileRow) string { return p.ID },
		name:      func(p ProfileRow) string { return fold(p.Name) },
		canRemove: func(p ProfileRow) bool { return !p.Active && !used[p.ID] },
		skip:      func(id string) { b.keepLater(Dictionary, "profile", id) },
	}
	d.Profiles, _ = profiles.merge(before.Profiles, after.Profiles, d.Profiles)
	exists := map[string]bool{}
	for _, p := range d.Profiles {
		exists[p.ID] = true
	}
	d.Terms = slices.DeleteFunc(merged, func(row TermRow) bool {
		if exists[row.Profile] {
			return false
		}
		terms.skip(terms.id(row))
		return true
	})
}
