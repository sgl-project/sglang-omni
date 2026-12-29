package transfer

import (
	"maps"
	"slices"
	"strings"
)

// A legacy client has a single unnamed dictionary in SQLite. Project just
// that dictionary under the selected portable name in both directions.
func projectProfile(d *Document, selected string) {
	if d.DatabaseVersion >= 11 || selected == "" {
		return
	}
	for n, item := range d.Items {
		switch item.Kind {
		case "profile":
			d.Items[n].Value = marshal(selected)
		case "term":
			d.Items[n].Profile = selected
		}
	}
}

// A profile rename changes the association of every child, even a child
// created offline on a different device. A deletion concurrent with new
// children is a real conflict; never publish terms without a parent.
func (s *syncState) reconcileProfiles(o Options, result *SyncResult) map[string]bool {
	unresolved := map[string]bool{}
	if !slices.Contains(o.Sections, Dictionary) {
		return unresolved
	}
	orphan := map[string][]string{}
	for k, e := range s.Entries {
		if e.Wire.Kind != "term" || e.Removed {
			continue
		}
		pid, _, _ := strings.Cut(e.Wire.ID, "/")
		parent := "profile/" + pid
		p := s.Entries[parent]
		if p == nil || p.Removed {
			orphan[parent] = append(orphan[parent], k)
			continue
		}
		if name := as[string](p.Wire.Value); e.Wire.Profile != name {
			e.Wire.Profile = name
			e.Stamp = joinClock(e.Stamp, p.Stamp)
			e.Pending = true
		}
	}
	for _, k := range slices.Sorted(maps.Keys(orphan)) {
		keys := orphan[k]
		slices.Sort(keys)
		p := s.Entries[k]
		if p == nil {
			p = &entry{Wire: emptyItem(k), Removed: true}
			s.Entries[k] = p
		}
		name := s.Entries[keys[0]].Wire.Profile
		keep := Local
		if !p.Pending {
			keep = Remote
		}
		choice := decision(o, k)
		if choice != Local && choice != Remote {
			var words []string
			for _, key := range keys {
				words = append(words, as[word](s.Entries[key].Wire.Value).Term)
			}
			c := Change{Key: k, Section: Dictionary, Label: name, Action: Conflict, Reason: "dictionary-not-empty"}
			if keep == Local {
				c.Current = strings.Join(words, ", ")
			} else {
				c.Incoming = strings.Join(words, ", ")
			}
			result.Changes = append(result.Changes, c)
			unresolved[k] = true
			for _, key := range keys {
				unresolved[key] = true
			}
			continue
		}
		stamp := joinClock(p.Stamp, clock{s.Device: s.revision()})
		for _, key := range keys {
			stamp = joinClock(stamp, s.Entries[key].Stamp)
		}
		if choice == keep {
			restored := p.Wire
			restored.Value = marshal(name)
			s.change(p, restored, false, stamp, "")
			for _, key := range keys {
				child := s.Entries[key]
				child.Wire.Profile = name
				child.Stamp = joinClock(child.Stamp, stamp)
			}
		} else {
			p.Stamp = stamp
			for _, key := range keys {
				child := s.Entries[key]
				s.change(child, emptyItem(key), true, stamp, "")
			}
		}
	}
	return unresolved
}
