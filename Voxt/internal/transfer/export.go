package transfer

import (
	"cmp"
	"encoding/json"
	"errors"
	"slices"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/appctx"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/snippet"
)

type word struct {
	Term    string   `json:"term"`
	Aliases []string `json:"aliases,omitempty"`
	Note    string   `json:"note,omitempty"`
	Enabled bool     `json:"enabled"`
}
type scene struct {
	Name     string          `json:"name"`
	Prompt   string          `json:"prompt,omitempty"`
	Enabled  bool            `json:"enabled"`
	Features appctx.Features `json:"features"`
	URLs     []string        `json:"urls,omitempty"`
	Apps     []string        `json:"apps,omitempty"`
	Cleanup  appctx.Cleanup  `json:"transcribeCleanup,omitempty"`
}
type phrase struct {
	Trigger string `json:"trigger"`
	Text    string `json:"text"`
}

func ActiveProfile(data Data) string {
	for _, p := range data.Profiles {
		if p.Active {
			return p.Name
		}
	}
	return ""
}

func Export(data Data, src Source) (Document, error) {
	l, err := readLocal(data)
	if err != nil {
		return Document{}, err
	}
	if src.Sections == nil {
		src.Sections = Defaults
	}
	if err = validateSections(src.Sections); err != nil {
		return Document{}, err
	}
	doc := Document{Format: Format, FormatVersion: FormatVersion, DatabaseVersion: data.Version, SettingsVersion: l.version,
		SourcePlatform: platform(src.Platform), SourceVersion: src.Version, ExportedAt: time.Now().UTC(), Sections: slices.Clone(src.Sections)}
	has := func(s string) bool { return slices.Contains(src.Sections, s) }
	add := func(kind, id string, value any) {
		doc.Items = append(doc.Items, Item{Kind: kind, ID: id, Value: marshal(value)})
	}
	for k, f := range fields {
		if !has(f.section) || l.version < f.min {
			continue
		}
		v := normalized(get(l.root, k))
		// Voxt omits false for these switches. Treating an omitted false
		// as unknown makes it impossible to turn a setting off on a peer.
		if len(v) == 0 && omittedFalse(k) {
			parent, _, _ := strings.Cut(k, ".")
			if len(l.root[parent]) != 0 {
				v = marshal(false)
			}
		}
		if len(v) == 0 || string(v) == "null" {
			continue
		}
		doc.Items = append(doc.Items, Item{Kind: "option", ID: k, Value: v})
	}
	if has(Dictionary) {
		names := map[string]string{}
		for _, p := range data.Profiles {
			if src.Profile != "" && !strings.EqualFold(src.Profile, p.Name) && p.ID != src.Profile {
				continue
			}
			names[p.ID] = p.Name
			add("profile", p.ID, p.Name)
		}
		if len(names) == 0 {
			return Document{}, errors.New("dictionary profile not found")
		}
		for _, t := range data.Terms {
			if n, ok := names[t.Profile]; ok {
				value := word{t.Term, t.Aliases, t.Note, t.Enabled}
				doc.Items = append(doc.Items, Item{Kind: "term", ID: t.Profile + "/" + t.ID, Profile: n, Value: marshal(value)})
			}
		}
	}
	if has(Rules) {
		for _, o := range l.groups {
			g := as[appctx.Group](marshal(o))
			s := scene{Name: g.Name, Prompt: g.Prompt, Enabled: g.Enabled, Features: g.Features, URLs: fileAddresses(g.URLs), Cleanup: g.TranscribeCleanup}
			for _, a := range g.Apps {
				if n := strings.TrimSpace(a.Name); n != "" && !strings.ContainsAny(n, "/\\") && !slices.Contains(s.Apps, n) {
					s.Apps = append(s.Apps, n)
				}
			}
			add("rule", g.ID, s)
		}
	}
	if has(Snippets) && data.Version >= 13 {
		for _, o := range l.snippets {
			s := as[snippet.Snippet](marshal(o))
			add("snippet", s.ID, phrase{s.Trigger, s.Text})
		}
	}
	if has(Services) {
		for _, ns := range []string{"asr", "llm"} {
			for _, p := range as[[]settings.Provider](get(l.root, "providers."+ns)) {
				clean, ok := portableProvider(ns, p)
				if ok {
					add("provider", ns+"."+p.ID, clean)
				} else {
					doc.ExcludedServices++
				}
			}
		}
	}
	if has(Shortcuts) {
		keys := object{}
		for _, k := range keyPaths {
			if v := get(l.root, k); len(v) > 0 && string(v) != "null" {
				keys[k] = v
			}
		}
		if len(keys) > 0 {
			add("keys", "features", keys)
		}
	}
	slices.SortStableFunc(doc.Items, func(a, b Item) int { return cmp.Compare(orderKey(a), orderKey(b)) })
	return doc, doc.validate()
}

func omittedFalse(k string) bool {
	switch k {
	case "general.copyResult", "dictionary.notesOff", "features.transcribe.structure",
		"features.transcribe.showCard", "features.translate.showCard",
		"features.transcribe.cleanAfterStop", "features.transcribe.cleanByTurn",
		"overlay.showTime", "overlay.hideLiveText":
		return true
	}
	return false
}

// Select projects a file onto a new set of sections. Re-exporting a
// received package must not silently include unchecked categories.
func Select(doc Document, src Source) (Document, error) {
	if err := doc.validate(); err != nil {
		return Document{}, err
	}
	if doc.DeviceID != "" || len(doc.Deleted) > 0 {
		return Document{}, errors.New("use folder sync for device snapshots")
	}
	if src.Sections == nil {
		src.Sections = Defaults
	}
	if err := validateSections(src.Sections); err != nil {
		return Document{}, err
	}
	selection := doc
	selection.Sections = nil
	selection.Items = nil
	for _, section := range src.Sections {
		if slices.Contains(doc.Sections, section) {
			selection.Sections = append(selection.Sections, section)
		}
	}
	if len(selection.Sections) == 0 {
		return Document{}, errors.New("no selected sections in file")
	}
	if !slices.Contains(selection.Sections, Services) {
		selection.ExcludedServices = 0
	}
	profile := ""
	if src.Profile != "" && slices.Contains(selection.Sections, Dictionary) {
		for _, item := range doc.Items {
			if item.Kind == "profile" && (item.ID == src.Profile || fold(as[string](item.Value)) == fold(src.Profile)) {
				if profile != "" {
					return Document{}, ErrProfile
				}
				profile = item.ID
			}
		}
		if profile == "" {
			return Document{}, ErrProfile
		}
	}
	for _, item := range doc.Items {
		if !slices.Contains(selection.Sections, item.Section()) {
			continue
		}
		if profile != "" && (item.Kind == "profile" && item.ID != profile ||
			item.Kind == "term" && !strings.HasPrefix(item.ID, profile+"/")) {
			continue
		}
		selection.Items = append(selection.Items, item)
	}
	selection.ExportedAt = time.Now().UTC()
	return selection, selection.validate()
}

func orderKey(i Item) string {
	switch i.Kind {
	case "profile":
		return "0/" + i.ID
	case "provider":
		return "1/" + i.ID
	case "rule", "snippet":
		return "2/" + i.Kind // The order on the device matters.
	}
	return "3/" + i.Key()
}

func itemsByKey(doc Document) map[string]Item {
	out := make(map[string]Item, len(doc.Items))
	for _, v := range doc.Items {
		out[v.Key()] = v
	}
	return out
}

func (d Document) ProfileNames() []string {
	var names []string
	for _, r := range d.Items {
		if r.Kind == "profile" {
			names = append(names, as[string](r.Value))
		}
	}
	return names
}

func (d Document) Bytes() int { return len(marshal(d)) }

func strictValue[T any](data json.RawMessage) (T, error) {
	var result T
	if string(normalized(data)) == "null" {
		return result, errors.New("null value")
	}
	err := decode(data, &result)
	return result, err
}

// fileAddresses gives the addresses of a rule as the file takes them. A
// rule is matched without its query and fragment
// (appctx.CanonicalPattern), and the file takes neither.
func fileAddresses(urls []string) []string {
	var addresses []string
	for _, u := range urls {
		if i := strings.IndexAny(u, "?#"); i >= 0 {
			u = strings.TrimSuffix(u[:i], "*") + "*"
		}
		if !slices.Contains(addresses, u) {
			addresses = append(addresses, u)
		}
	}
	return addresses
}
