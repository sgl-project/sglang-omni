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

const (
	Add      = "add"
	Update   = "update"
	Merge    = "merge"
	Remove   = "delete"
	Conflict = "conflict"
	Keep     = "keep"
	Skip     = "skip"
	Local    = "local"
	Remote   = "remote"
)

var ErrConflict = errors.New("resolve conflicts before applying")
var ErrProfile = errors.New("select one source dictionary for this device")
var ErrStale = errors.New("the preview has changed, review it again")

type Options struct {
	Platform string
	Sections []string
	Profile  string
	// Choices are keyed by Change.Key. Policy is the fallback decision.
	Choices map[string]string
	Policy  string
	// Available maps a portable namespace and model name to a verified local ID.
	Available map[string]string
	Apps      []appctx.App
	MapApps   map[string]appctx.App
	// Acknowledgements are bound to the precise resolved endpoint.
	Approved map[string]string
	// Must positively establish that no key is bound before changing address.
	Vacant func(account string) bool
}

type Change struct {
	Key      string `json:"key"`
	Section  string `json:"section"`
	Label    string `json:"label"`
	Action   string `json:"action"`
	Reason   string `json:"reason,omitempty"`
	Current  string `json:"current,omitempty"`
	Incoming string `json:"incoming,omitempty"`
	Endpoint string `json:"endpoint,omitempty"`
}

type Plan struct {
	Before, After Data     `json:"-"`
	Changes       []Change `json:"changes"`
	Token         string   `json:"token"`
	Unchanged     int      `json:"unchanged"`
	// Seal binds the private before/after data to what was reviewed.
	seal    string
	vacant  func(string) bool
	recheck []string
}

func (p Plan) Count(action string) int {
	n := 0
	for _, v := range p.Changes {
		if v.Action == action {
			n++
		}
	}
	return n
}

func (p Plan) Changed() bool { return fingerprint(p.Before) != fingerprint(p.After) }
func (p Plan) blocked() bool { return p.Count(Conflict) != 0 }
func reviewPriority(c Change) int {
	switch {
	case c.Action == Conflict:
		return 0
	case c.Reason == "confirm-endpoint" || strings.Contains(c.Reason, "map-apps "):
		return 1
	case c.Action == Remove:
		return 2
	}
	return 3
}

func (p *Plan) sign(input string) {
	slices.SortStableFunc(p.Changes, func(a, b Change) int {
		return cmp.Compare(reviewPriority(a), reviewPriority(b))
	})
	// CLI previews are regenerated at commit time. Exclude wall-clock
	// metadata but bind the actual chosen local app IDs and model mapping.
	outcome := p.After.Clone()
	for n := range outcome.Terms {
		outcome.Terms[n].Created, outcome.Terms[n].Updated = 0, 0
	}
	p.Token = digest(marshal([]any{fingerprint(p.Before), input, p.Changes, fingerprint(outcome)}))
	p.seal = digest(marshal([]any{p.Token, p.Changes, fingerprint(p.Before), fingerprint(p.After)}))
}

type builder struct {
	l        *local
	plan     Plan
	opt      Options
	src      string
	items    map[string]Item
	match    map[string]string
	profiles map[string]string
	terms    map[string]int
	names    map[string]string
	created  int64
	selected string
	sync     bool
	applied  map[string]string
	// Only local IDs from the previous verified binding can override name matching.
	links map[string]string
}

func fold(s string) string { return strings.ToLower(strings.Join(strings.Fields(s), " ")) }
func nameOf(i Item) string {
	switch i.Kind {
	case "profile":
		return fold(as[string](i.Value))
	case "term":
		return fold(i.Profile) + "\x00" + fold(as[word](i.Value).Term)
	case "rule":
		return fold(as[scene](i.Value).Name)
	case "snippet":
		return snippet.TriggerKey(as[phrase](i.Value).Trigger)
	}
	return i.ID
}

func identity(i Item) string { return i.Kind + "/" + nameOf(i) }

func newBuilder(before Data, src string, opt Options) (*builder, error) {
	l, err := readLocal(before)
	if err != nil {
		return nil, err
	}
	localDoc, err := Export(before, Source{Sections: opt.Sections, Platform: opt.Platform})
	if err != nil {
		return nil, err
	}
	b := &builder{l: l, plan: Plan{Before: before, vacant: opt.Vacant}, opt: opt, src: src, created: time.Now().UnixMilli(),
		items: itemsByKey(localDoc), match: map[string]string{}, terms: map[string]int{}, names: map[string]string{},
		profiles: map[string]string{}, applied: map[string]string{}, links: map[string]string{}}
	for _, v := range localDoc.Items {
		k := identity(v)
		if _, exists := b.match[k]; exists {
			b.match[k] = "?"
		} else {
			b.match[k] = v.Key()
		}
	}
	for _, p := range before.Profiles {
		b.names[p.ID] = p.Name
	}
	for n, t := range before.Terms {
		b.terms[t.Profile+"/"+t.ID] = n
	}
	return b, nil
}

func Preview(before Data, doc Document, opt Options) (Plan, error) {
	if err := doc.validate(); err != nil {
		return Plan{}, err
	}
	if doc.DeviceID != "" || len(doc.Deleted) != 0 {
		return Plan{}, errors.New("use folder sync for device snapshots")
	}
	if opt.Sections == nil {
		opt.Sections = Defaults
	}
	if err := validateSections(opt.Sections); err != nil {
		return Plan{}, err
	}
	b, err := newBuilder(before, doc.SourcePlatform, opt)
	if err != nil {
		return Plan{}, err
	}
	if slices.Contains(opt.Sections, Dictionary) {
		if err := b.selectProfile(doc); err != nil {
			return Plan{}, err
		}
	}
	items := slices.Clone(doc.Items)
	slices.SortStableFunc(items, func(a, c Item) int { return cmp.Compare(orderKey(a), orderKey(c)) })
	incoming := map[string]bool{}
	for _, i := range items {
		if !slices.Contains(opt.Sections, i.Section()) {
			continue
		}
		if i.Kind == "profile" && b.selected != "" && i.ID != b.selected {
			continue
		}
		if i.Kind == "term" && b.selected != "" && !strings.HasPrefix(i.ID, b.selected+"/") {
			continue
		}
		k := identity(i)
		if incoming[k] {
			return Plan{}, errors.New("ambiguous duplicate name or trigger in the same group")
		}
		incoming[k] = true
		b.process(i)
	}
	doc.ExportedAt = time.Time{}
	return b.finish(digest(marshal(doc)) + doc.inputHash)
}

func (b *builder) selectProfile(doc Document) error {
	if len(doc.ProfileNames()) == 0 {
		return nil
	}
	if b.opt.Profile != "" {
		for _, i := range doc.Items {
			if i.Kind == "profile" && (i.ID == b.opt.Profile || fold(as[string](i.Value)) == fold(b.opt.Profile)) {
				if b.selected != "" {
					return ErrProfile
				}
				b.selected = i.ID
			}
		}
		if b.selected == "" {
			return ErrProfile
		}
	}
	if b.l.data.Version < 11 && len(doc.ProfileNames()) > 1 && b.selected == "" {
		return ErrProfile
	}
	return nil
}

func (b *builder) finish(input string) (Plan, error) {
	after, err := b.l.finish()
	if err != nil {
		return Plan{}, err
	}
	if _, err := readLocal(after); err != nil {
		return Plan{}, err
	}
	b.plan.After = after
	b.plan.sign(input)
	return b.plan, nil
}

func (b *builder) choice(key string) string {
	if d := b.opt.Choices[key]; d != "" {
		return d
	}
	return b.opt.Policy
}

func (b *builder) existing(i Item) (Item, bool) {
	k := b.links[i.Key()]
	if k == "" {
		if i.Kind == "term" {
			id, _, _ := strings.Cut(i.ID, "/")
			if p := b.profiles[id]; p != "" {
				i.Profile = b.names[p]
			}
		}
		k = b.match[identity(i)]
	}
	return b.items[k], k == "?"
}

func (b *builder) id(i Item) string {
	for n := 0; ; n++ {
		id := "v-" + digest(marshal([]any{i.Kind, i.ID, identity(i), n}))[:30]
		key := i.Kind + "/" + id
		if i.Kind == "term" {
			p, _, _ := strings.Cut(i.ID, "/")
			key = i.Kind + "/" + b.profiles[p] + "/" + id
		}
		if _, found := b.items[key]; !found {
			return id
		}
	}
}

func display(i Item) string {
	if i.Kind == "" {
		return ""
	}
	switch i.Kind {
	case "option", "profile":
		if s, err := strictValue[string](i.Value); err == nil {
			return s
		}
	case "snippet":
		return as[phrase](i.Value).Text
	case "provider":
		p := as[object](i.Value)
		return strings.TrimSpace(as[string](p["model"])+" "+as[string](p["endpoint"])) + " " + string(p["generation"])
	}
	return string(i.Value)
}

func describe(i, prev Item) Change {
	c := Change{Key: i.Key(), Section: i.Section(), Label: i.ID, Action: Add, Current: display(prev), Incoming: display(i)}
	if prev.Kind != "" {
		c.Action = Update
	}
	switch i.Kind {
	case "term":
		c.Label = i.Profile + " · " + as[word](i.Value).Term
	case "profile":
		c.Label = as[string](i.Value)
	case "rule":
		c.Label = as[scene](i.Value).Name
	case "snippet":
		c.Label = as[phrase](i.Value).Trigger
	}
	return c
}

func stop(c *Change, action, reason string) string { c.Action, c.Reason = action, reason; return "" }
func (b *builder) process(i Item) {
	prev, many := b.existing(i)
	c := describe(i, prev)
	if many {
		stop(&c, Skip, "ambiguous-name")
	} else if i.Kind == "profile" {
		b.applied[i.Key()] = b.profile(i, prev, &c)
	} else if same(i, prev) && i.Kind != "rule" {
		b.applied[i.Key()] = prev.Key()
		b.plan.Unchanged++
		return
	} else if b.opt.Choices[i.Key()] == Local && !b.sync {
		stop(&c, Keep, "chosen-local")
	} else {
		var target string
		switch i.Kind {
		case "term":
			target = b.term(i, prev, &c)
		case "option":
			target = b.option(i, prev, &c)
		case "snippet":
			target = b.phrase(i, prev, &c)
		case "rule":
			target = b.group(i, prev, &c)
		case "provider":
			target = b.provider(i, &c)
		case "keys":
			ok, reason := b.l.shortcuts(i.Value, b.src, platform(b.opt.Platform))
			if ok {
				target = i.Key()
				c.Reason = reason
			} else {
				stop(&c, Skip, reason)
			}
		}
		b.applied[i.Key()] = target
	}
	if c.Action == "" {
		b.plan.Unchanged++
		return
	}
	b.plan.Changes = append(b.plan.Changes, c)
}

func (b *builder) needsChoice(i, prev Item, c *Change, reason string) bool {
	if b.sync || prev.Kind == "" || same(i, prev) || b.choice(i.Key()) == Remote {
		return false
	}
	if b.choice(i.Key()) == Local {
		stop(c, Keep, "chosen-local")
	} else {
		stop(c, Conflict, reason)
	}
	return true
}

func (b *builder) option(i, prev Item, c *Change) string {
	f := fields[i.ID]
	if b.l.version < f.min {
		return stop(c, Skip, "requires-newer-version")
	}
	if f.typ == "model" {
		requested := as[string](i.Value)
		ns := "llm"
		if strings.HasSuffix(i.ID, ".asr") {
			ns = "asr"
		}
		parts := strings.Split(i.ID, ".")
		mapped := b.opt.Available[parts[1]+"/"+ns+"."+requested]
		if mapped == "" {
			mapped = b.opt.Available[ns+"."+requested]
		}
		// A Qwen Python worker can use the 1.7B weights only. The desktop
		// resolver checks installed features. An offline override cannot
		// enable an incompatible local Windows speech model either.
		if platform(b.opt.Platform) == "windows" && ns == "asr" && strings.HasPrefix(mapped, "asr.") && mapped != "asr.accurate" {
			return stop(c, Skip, "model-not-ready")
		}
		if requested == "" || !modelID.MatchString(mapped) {
			return stop(c, Skip, "model-not-ready")
		}
		i.Value = marshal(mapped)
		if mapped != requested {
			c.Reason = "model-mapped " + mapped
		}
		if same(i, prev) {
			c.Action = ""
			return prev.Key()
		}
	}
	if f.section == Prompts && f.typ == "text" && strings.TrimSpace(c.Current) != "" && b.needsChoice(i, prev, c, "different-prompt") {
		return ""
	}
	if f.typ == "selectionAction" && as[string](i.Value) == settings.SelectionTranscribe {
		if len(get(b.l.root, i.ID)) == 0 {
			c.Action = ""
			return ""
		}
		b.l.set(i.ID, nil)
		c.Action, c.Incoming = Remove, ""
		return i.Key()
	}
	b.l.set(i.ID, i.Value)
	return i.Key()
}

func setMember(row object, name string, value any) {
	raw, ok := value.(json.RawMessage)
	if !ok {
		raw = marshal(value)
	}
	if string(raw) == "null" || len(raw) == 0 {
		delete(row, name)
	} else {
		row[name] = raw
	}
}
