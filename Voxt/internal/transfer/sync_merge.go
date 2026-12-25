package transfer

import (
	"errors"
	"maps"
	"slices"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/dict"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// The first match uses a logical name, not a foreign row ID. Thereafter
// LocalKey tracks renames while Wire.ID stays constant on every device.
func wireItem(i Item, profiles map[string]string) Item {
	switch i.Kind {
	case "profile", "snippet", "rule":
		i.ID = digest([]byte(identity(i)))[:32]
	case "term":
		p, _, _ := strings.Cut(i.ID, "/")
		i.ID = profiles[p] + "/" + digest([]byte(nameOf(i)))[:32]
	}
	return i
}

func content(i Item) string {
	if i.Kind == "" {
		return ""
	}
	return digest(marshal([]any{i.Kind, i.Profile, comparableValue(i.Value)}))
}

func (s *syncState) scan(local Document) error {
	bindings := map[string]string{}
	for k, e := range s.Entries {
		if e.LocalKey != "" {
			bindings[e.LocalKey] = k
		}
	}
	live := map[string]bool{}
	localByKey := itemsByKey(local)
	names := map[string]bool{}
	profiles := map[string]string{}
	for _, item := range local.Items {
		wire := wireItem(item, profiles)
		name := identity(item)
		if names[name] {
			return errors.New("duplicate logical name, rename one before syncing")
		}
		names[name] = true
		key := bindings[item.Key()]
		if key != "" {
			wire.ID = s.Entries[key].Wire.ID
		} else {
			key = wire.Key()
			// After a rename the original name can be reused. Its first
			// hash still belongs to the renamed row, even if a freshly
			// created row sorts before that row in the local database.
			if occupied := s.Entries[key]; occupied != nil && occupied.LocalKey != "" && occupied.LocalKey != item.Key() {
				if owner, ok := localByKey[occupied.LocalKey]; ok && identity(owner) != name {
					id := digest(marshal([]string{key, s.Device, item.Key()}))[:32]
					if wire.Kind == "term" {
						prefix, _, _ := strings.Cut(wire.ID, "/")
						id = prefix + "/" + id
					}
					wire.ID = id
					key = wire.Key()
				}
			}
		}
		if live[key] {
			return errors.New("duplicate logical record, rename one before syncing")
		}
		live[key] = true
		if item.Kind == "profile" {
			profiles[item.ID] = wire.ID
		}
		e := s.Entries[key]
		if e == nil {
			e = &entry{}
			s.Entries[key] = e
		}
		h := content(item)
		if e.Hash != h {
			if e.Pending && e.Hash == "" && e.LocalKey == "" {
				// A previously unsupported setting now exists on this machine.
				e.LocalKey = item.Key()
				e.Hash = h
				continue
			}
			s.markLocal(e, wire, false)
			e.Hash = h
		}
		e.LocalKey = item.Key()
	}
	for k, e := range s.Entries {
		if !slices.Contains(local.Sections, e.Wire.Section()) || live[k] || e.Removed || e.Hash == "" {
			continue
		}
		if local.DatabaseVersion < 13 && e.Wire.Kind == "snippet" || e.Wire.Kind == "option" && fields[e.Wire.ID].min > local.SettingsVersion {
			continue
		}
		if e.Wire.Kind == "provider" || e.Wire.Kind == "keys" {
			// Removing a key or a credential-bearing service is always local.
			delete(s.Entries, k)
			continue
		}
		s.markLocal(e, emptyItem(k), true)
	}
	return nil
}

func decision(o Options, key string) string {
	if c := o.Choices[key]; c != "" {
		return c
	}
	return o.Policy
}

func (s *syncState) receive(p packet, o Options, report *SyncResult, receiveOnly bool) error {
	// A peer cannot author a change for this device that it has never published.
	for _, v := range p.Clocks {
		if v[s.Device] > s.Sent.Revision {
			return ErrFork
		}
	}
	d := p.Doc
	items := itemsByKey(d)
	defaultData := Data{Version: 13, Docs: map[string]string{settings.Key: string(marshal(settings.Defaults()))},
		Profiles: []ProfileRow{{ID: "default", Name: "Default", Active: true}}}
	defaults, err := Export(defaultData, Source{Sections: o.Sections})
	if err != nil {
		return err
	}
	builtins := itemsByKey(defaults)
	for _, key := range slices.Sorted(maps.Keys(p.Clocks)) {
		v := p.Clocks[key]
		i, exists := items[key]
		if !exists {
			i = emptyItem(key)
		}
		if !slices.Contains(o.Sections, i.Section()) {
			continue
		}
		e := s.Entries[key]
		follow := func() {
			if receiveOnly {
				e.Follow = maps.Clone(v)
			}
		}
		if e == nil {
			e = &entry{}
			s.Entries[key] = e
			s.change(e, i, !exists, v, d.SourcePlatform)
			follow()
			continue
		}
		identical := e.Removed == !exists && (!exists || same(e.Wire, i))
		if e.Stamp.covers(v) {
			if v.covers(e.Stamp) && !identical {
				return ErrFork
			}
			continue
		}
		if identical {
			e.Stamp = joinClock(e.Stamp, v)
			follow()
			continue
		}
		// A receive-only peer cannot publish its acknowledgement. A
		// descendant of the accepted remote value is a fast-forward until
		// a real local edit invalidates Follow. Retain the full clock if
		// the user later switches to two-way sync.
		if v.covers(e.Stamp) || len(e.Follow) != 0 && v.covers(e.Follow) {
			s.change(e, i, !exists, joinClock(e.Stamp, v), d.SourcePlatform)
			follow()
			continue
		}
		// Concurrent edits. Choosing a side creates a version that dominates
		// both inputs, so a delayed peer cannot undo the resolution.
		choice := decision(o, key)
		resolved := joinClock(e.Stamp, v)
		if choice == "" && exists && !e.Removed && i.Kind == "term" {
			merged, ok := mergeWord(as[word](e.Wire.Value), as[word](i.Value), e.shared(v))
			if ok && len(merged.Aliases) <= dict.MaxAliases {
				i.Value = marshal(merged)
				s.change(e, i, false, resolved, d.SourcePlatform)
				continue
			}
		}
		if choice == "" && exists && !e.Removed && i.Kind == "option" && len(e.Stamp) == 1 && len(v) == 1 {
			if same(e.Wire, builtins[key]) {
				choice = Remote
			}
			if same(i, builtins[key]) {
				choice = Local
			}
		}
		switch choice {
		case Local:
			resolved[s.Device] = s.revision()
			e.Stamp = resolved
		case Remote:
			resolved[s.Device] = s.revision()
			s.change(e, i, !exists, resolved, d.SourcePlatform)
			follow()
		default:
			label := i
			if !exists {
				label = e.Wire
			}
			c := describe(label, e.Wire)
			c.Action = Conflict
			c.Reason = "concurrent-edit"
			if !exists || e.Removed {
				c.Reason = "delete-vs-edit"
				if !exists {
					c.Incoming = ""
				} else {
					c.Current = ""
				}
			}
			report.Changes = append(report.Changes, c)
		}
	}
	return nil
}

func (s *syncState) planChanges(raw Data, src Document, o Options, report *SyncResult) (Plan, error) {
	b, err := newBuilder(raw, src.SourcePlatform, o)
	if err != nil {
		return Plan{}, err
	}
	b.sync = true
	unresolved := s.reconcileProfiles(o, report)
	b.plan.Changes = slices.Clone(report.Changes)
	var records, deletes []Item
	var groups []string
	for k, e := range s.Entries {
		if !slices.Contains(o.Sections, e.Wire.Section()) {
			continue
		}
		if e.LocalKey != "" {
			b.links[k] = e.LocalKey
			if prev, ok := b.items[e.LocalKey]; ok && e.Pending && !unresolved[k] {
				// Release the old name before resolving new records. The
				// existing record is still matched to its verified local ID.
				name := identity(prev)
				if (e.Removed || identity(e.Wire) != name) && b.match[name] == e.LocalKey {
					delete(b.match, name)
				}
			}
		}
		if e.Wire.Kind == "profile" && !e.Removed {
			groups = append(groups, as[string](e.Wire.Value))
			if e.LocalKey != "" {
				b.profiles[e.Wire.ID] = strings.TrimPrefix(e.LocalKey, "profile/")
			}
		}
		if !e.Pending || unresolved[k] {
			continue
		}
		if e.Removed {
			deletes = append(deletes, e.Wire)
		} else {
			records = append(records, e.Wire)
		}
	}
	slices.Sort(groups)
	if len(report.Profiles) == 0 {
		report.Profiles = groups
	}
	if raw.Version < 11 && len(groups) > 1 && slices.Contains(o.Sections, Dictionary) {
		if o.Profile == "" || !slices.Contains(groups, o.Profile) {
			return Plan{}, ErrProfile
		}
		for k, e := range s.Entries {
			if !e.Removed && e.Wire.Kind == "profile" && as[string](e.Wire.Value) == o.Profile {
				b.profiles[e.Wire.ID] = "default"
				b.links[k] = "profile/default"
			}
		}
	}
	cmpItem := func(a, c Item) int { return strings.Compare(orderKey(a)+"/"+a.Key(), orderKey(c)+"/"+c.Key()) }
	slices.SortFunc(records, cmpItem)
	slices.SortFunc(deletes, func(a, c Item) int { return -cmpItem(a, c) })
	lookup := map[string]string{}
	for _, i := range records {
		e := s.Entries[i.Key()]
		if raw.Version < 11 && o.Profile != "" {
			if i.Kind == "term" && i.Profile != o.Profile || i.Kind == "profile" && as[string](i.Value) != o.Profile {
				continue
			}
		}
		if e.LocalKey == "" {
			if other, ok := b.match[identity(i)]; ok && other != "" {
				if other == "?" {
					return Plan{}, errors.New("ambiguous local record")
				}
				for k, current := range s.Entries {
					if k != i.Key() && current.LocalKey == other && !current.Removed {
						return Plan{}, errors.New("duplicate after a rename, rename the local record first")
					}
				}
			}
		}
		if n := lookup[identity(i)]; n != "" && n != i.Key() {
			return Plan{}, errors.New("duplicate incoming name")
		}
		lookup[identity(i)] = i.Key()
		b.src = e.From
		b.process(i)
	}
	for _, i := range deletes {
		e := s.Entries[i.Key()]
		b.remove(e)
	}
	p, err := b.finish(digest(marshal([]any{report.Token, o.Choices, o.Policy, o.Approved, o.MapApps})))
	if err != nil {
		return Plan{}, err
	}
	after, err := Export(p.After, Source{Sections: o.Sections, Platform: src.SourcePlatform})
	if err != nil {
		return Plan{}, err
	}
	projectProfile(&after, o.Profile)
	actual := itemsByKey(after)
	pending := map[string]bool{}
	for _, c := range p.Changes {
		if c.Action == Skip || c.Action == Conflict || strings.Contains(c.Reason, "map-apps") {
			pending[c.Key] = true
		}
	}
	for key, e := range s.Entries {
		if !slices.Contains(o.Sections, e.Wire.Section()) {
			continue
		}
		if id := b.applied[key]; id != "" {
			e.LocalKey = id
		}
		if e.Removed && e.Pending && !pending[key] {
			e.Pending = false
			e.Hash = ""
			e.LocalKey = ""
		}
		if e.Pending && e.LocalKey != "" {
			e.Hash = content(actual[e.LocalKey])
			if !pending[key] && b.applied[key] != "" {
				e.Pending = false
			}
		}
		if e.Pending {
			if raw.Version < 11 && o.Profile != "" && (e.Wire.Kind == "term" && e.Wire.Profile != o.Profile ||
				e.Wire.Kind == "profile" && as[string](e.Wire.Value) != o.Profile) {
				continue
			}
			report.Pending++
		}
	}
	return p, nil
}

func (b *builder) remove(e *entry) {
	if e.LocalKey == "" {
		return
	}
	current, ok := b.items[e.LocalKey]
	if !ok {
		return
	}
	ch := describe(current, current)
	ch.Key = e.Wire.Key()
	ch.Action = Remove
	ch.Incoming = ""
	switch current.Kind {
	case "option":
		if current.Section() == Models {
			stop(&ch, Skip, "keep-local-model")
		} else {
			b.l.set(current.ID, nil)
		}
	case "profile":
		d := &b.l.data
		id := current.ID
		if d.Version < 11 || len(d.Profiles) <= 1 || slices.ContainsFunc(d.Terms, func(t TermRow) bool { return t.Profile == id }) {
			stop(&ch, Conflict, "dictionary-not-empty")
		} else {
			d.Profiles = slices.DeleteFunc(d.Profiles, func(p ProfileRow) bool { return p.ID == id })
			if ActiveProfile(*d) == "" {
				d.Profiles[0].Active = true
			}
		}
	case "term":
		d := &b.l.data
		d.Terms = slices.DeleteFunc(d.Terms, func(t TermRow) bool { return t.Profile+"/"+t.ID == current.ID })
	case "rule":
		if n := objectAt(b.l.groups, current.ID); n >= 0 {
			if as[string](b.l.groups[n]["autoKey"]) != "" {
				stop(&ch, Skip, "local-auto-key")
			} else {
				b.l.groups = slices.Delete(b.l.groups, n, n+1)
				b.l.groupsDirty = true
			}
		}
	case "snippet":
		if n := objectAt(b.l.snippets, current.ID); n >= 0 {
			b.l.snippets = slices.Delete(b.l.snippets, n, n+1)
			b.l.snippetsDirty = true
		}
	default:
		stop(&ch, Skip, "manual-only")
	}
	b.plan.Changes = append(b.plan.Changes, ch)
}
