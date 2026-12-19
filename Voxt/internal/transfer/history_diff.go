package transfer

import (
	"bytes"
	"maps"
	"slices"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// Restore through the same service allowlist as import. Do not put old
// advanced JSON or an old App ID back onto a newly configured account.
func (b *builder) restoreServices(src, applied *local) {
	for _, ns := range []string{"llm", "asr"} {
		path := "providers." + ns
		live := as[[]object](get(b.l.root, path))
		saved := as[[]object](get(src.root, path))
		written := as[[]object](get(applied.root, path))
		canUndo := func(id string, original, current object) bool {
			var after object
			if n := objectAt(written, id); n >= 0 {
				after = written[n]
			}
			if equalValue(marshal(original), marshal(after)) || equalValue(marshal(original), marshal(current)) {
				return false
			}
			if equalValue(marshal(after), marshal(current)) {
				return true
			}
			// Updating a service retains local advanced settings. Removing
			// one would discard those edits, so require an exact match.
			if original != nil && current != nil && after != nil {
				got, ok := portableProvider(ns, as[settings.Provider](marshal(current)))
				want, known := portableProvider(ns, as[settings.Provider](marshal(after)))
				if ok && known && bytes.Equal(marshal(got), marshal(want)) {
					return true
				}
			}
			b.keepLater(Services, "provider", ns+"."+id)
			return false
		}
		for _, row := range saved {
			p := as[settings.Provider](marshal(row))
			id := ns + "." + p.ID
			n := objectAt(live, p.ID)
			var now object
			if n >= 0 {
				now = live[n]
			}
			if !canUndo(p.ID, row, now) {
				continue
			}
			var current Item
			if n >= 0 {
				old, ok := portableProvider(ns, as[settings.Provider](marshal(live[n])))
				if ok {
					current = Item{Kind: "provider", ID: id, Value: marshal(old)}
				}
			}
			clean, ok := portableProvider(ns, p)
			if !ok {
				b.plan.Changes = append(b.plan.Changes, Change{Key: "provider/" + id, Section: Services, Label: id, Action: Skip, Reason: "manual-only"})
				continue
			}
			target := Item{Kind: "provider", ID: id, Value: marshal(clean)}
			if same(target, current) {
				continue
			}
			change := describe(target, current)
			b.provider(target, &change)
			b.plan.Changes = append(b.plan.Changes, change)
		}
		// Remove a newly imported service only when it still has no
		// credential or local-only advanced settings.
		for _, row := range live {
			p := as[settings.Provider](marshal(row))
			if objectAt(saved, p.ID) >= 0 || !canUndo(p.ID, nil, row) {
				continue
			}
			id := ns + "." + p.ID
			change := Change{Key: "provider/" + id, Section: Services, Label: id, Action: Skip, Reason: "manual-only"}
			clean, ok := portableProvider(ns, p)
			if ok && bytes.Equal(marshal(clean), marshal(p)) && b.opt.Vacant != nil && b.opt.Vacant(id) {
				b.plan.recheck = append(b.plan.recheck, id)
				list := as[[]object](get(b.l.root, path))
				at := objectAt(list, p.ID)
				list = slices.Delete(list, at, at+1)
				b.l.set(path, marshal(list))
				change.Current = display(Item{Kind: "provider", ID: id, Value: marshal(clean)})
				change.Action, change.Reason = Remove, ""
			}
			b.plan.Changes = append(b.plan.Changes, change)
		}
	}
}

// Show deletions explicitly and compare by stable local IDs. Service changes
// already include the proof of approval from restoreServices.
func (p *Plan) restoreDiff(sections []string) error {
	which := Source{Sections: slices.DeleteFunc(slices.Clone(sections), func(k string) bool { return k == Services })}
	if len(which.Sections) == 0 {
		return nil
	}
	a, err := Export(p.Before, which)
	if err != nil {
		return err
	}
	z, err := Export(p.After, which)
	if err != nil {
		return err
	}
	left := itemsByKey(a)
	for _, item := range z.Items {
		old := left[item.Key()]
		delete(left, item.Key())
		if same(item, old) {
			p.Unchanged++
			continue
		}
		p.Changes = append(p.Changes, describe(item, old))
	}
	for _, k := range slices.Sorted(maps.Keys(left)) {
		change := describe(left[k], left[k])
		change.Action, change.Incoming = Remove, ""
		p.Changes = append(p.Changes, change)
	}
	return nil
}
