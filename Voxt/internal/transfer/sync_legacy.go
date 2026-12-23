package transfer

import (
	"context"
	"errors"
	"maps"
	"slices"
)

// A single-dictionary client has no local name to sync. Resolve the
// projected group against the actual peer packets before scanning it.
// Otherwise a typo can be misinterpreted as a local rename.
func (w *work) selectLegacy(ctx context.Context, raw Data) error {
	if !slices.Contains(w.req.Options.Sections, Dictionary) {
		return nil
	}
	s := &w.s
	if raw.Version >= 11 {
		if s.LegacyProfile != "" {
			// An upgrade creates a new, named local Default profile. Do not
			// publish that as a rename of a different profile on the peer.
			if fold(s.LegacyProfile) != "default" {
				w.detachLegacy()
			}
			s.LegacyProfile = ""
		}
		return nil
	}
	available := map[string]bool{}
	w.packets = map[string]packet{}
	for _, f := range w.files {
		if err := ctx.Err(); err != nil {
			return err
		}
		if f.id == s.Device || slices.Contains(w.req.Ignored, f.id) || w.req.Mode == Send {
			continue
		}
		p, err := parsePacket(f.raw, w.req.Password, f.id)
		if err != nil {
			return err
		}
		if prev := s.Peers[f.id]; prev.Revision > p.Doc.Revision {
			continue
		}
		w.packets[f.id] = p
		for _, name := range p.Doc.ProfileNames() {
			available[name] = true
		}
	}
	w.result.Profiles = slices.Sorted(maps.Keys(available))
	chosen := w.req.Options.Profile
	if chosen == "" {
		chosen = s.LegacyProfile
	}
	if len(available) > 0 {
		if chosen == "" && len(available) == 1 {
			chosen = w.result.Profiles[0]
		}
		if chosen == "" {
			return ErrProfile
		}
		if !available[chosen] {
			matched := ""
			for name := range available {
				if fold(name) == fold(chosen) {
					if matched != "" {
						return ErrProfile
					}
					matched = name
				}
			}
			if matched == "" {
				return ErrProfile
			}
			chosen = matched
		}
	}
	if chosen != "" && !goodLabel(chosen, 1000) {
		return errors.New("invalid dictionary name")
	}
	if chosen != s.LegacyProfile && s.LastConfig.Version != 0 {
		// Restart just these bindings. No tombstone is sent for the old
		// projection. Its records remain on devices supporting that group.
		w.detachLegacy()
	}
	s.LegacyProfile = chosen
	w.req.Options.Profile = chosen
	return nil
}

func (w *work) detachLegacy() {
	s := &w.s
	for k, e := range s.Entries {
		if e.Wire.Section() == Dictionary {
			delete(s.Entries, k)
		}
	}
	w.refreshPeers = true
}

func (w *work) peerPacket(f folderFile) (packet, error) {
	p, ok := w.packets[f.id]
	if !ok {
		return parsePacket(f.raw, w.req.Password, f.id)
	}
	name := w.s.LegacyProfile
	if name == "" {
		return p, nil
	}
	// Receipt is driven by clocks. Exclude unrelated live records and
	// deletions unknown to this binding. Never relay another dictionary
	// through a client that cannot represent it.
	p.Clocks = maps.Clone(p.Clocks)
	for _, i := range p.Doc.Items {
		if (i.Kind == "profile" && as[string](i.Value) != name) ||
			(i.Kind == "term" && i.Profile != name) {
			delete(p.Clocks, i.Key())
		}
	}
	for _, k := range p.Doc.Deleted {
		if emptyItem(k).Section() == Dictionary && w.s.Entries[k] == nil {
			delete(p.Clocks, k)
		}
	}
	return p, nil
}
