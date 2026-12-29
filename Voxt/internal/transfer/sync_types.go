package transfer

import (
	"bytes"
	"errors"
	"maps"
	"slices"
	"strings"
	"time"
)

const (
	Both        = "both"
	Send        = "send"
	Receive     = "receive"
	QuietPeriod = 3 * time.Second
	maxDevices  = 64
)

var (
	ErrFork   = errors.New("conflicting device file, keep both copies and check the sync folder")
	ErrFolder = errors.New("choose an existing sync folder outside the local data folder")
)

type SyncRequest struct {
	SourceVersion string
	Folder        string
	Mode          string
	Password      []byte
	Options       Options
	Ignored       []string
	Expect        string // Input snapshot for interactive conflict resolution.
	Review        string // Exact outcome for an already completed review.
	PreviewOnly   bool
	// A running app serializes a short SQLite write and its in-memory
	// preferences update. No cloud work is done under that lock.
	Apply func(Plan, func() error) error
}

type Device struct {
	ID       string `json:"id"`
	Platform string `json:"platform"`
	Revision uint64 `json:"revision"`
	Ignored  bool   `json:"ignored"`
}

type SyncResult struct {
	Result
	DeviceID  string   `json:"deviceId"`
	Devices   []Device `json:"devices"`
	Token     string   `json:"token"`
	Changes   []Change `json:"changes"`
	Published bool     `json:"published"`
	Revision  uint64   `json:"revision"`
	Pending   int      `json:"pending"`
	Shared    int      `json:"shared,omitempty"`
	Deletions int      `json:"deletionMarkers,omitempty"`
	Profiles  []string `json:"profiles,omitempty"`
	Plan      Plan     `json:"-"`
}

// A clock covers one logical record. Two edits on unrelated records never
// conflict just because either device was offline, or its clock was wrong.
type clock map[string]uint64

func (v clock) covers(other clock) bool {
	for k, n := range other {
		if v[k] < n {
			return false
		}
	}
	return true
}

func joinClock(a, b clock) clock {
	out := clock{}
	maps.Copy(out, a)
	for id, n := range b {
		out[id] = max(n, out[id])
	}
	return out
}

type packet struct {
	Doc    Document         `json:"document"`
	Clocks map[string]clock `json:"clocks"`
}

func parsePacket(data, password []byte, id string) (packet, error) {
	if !bytes.HasPrefix(data, []byte(magic)) {
		return packet{}, ErrPassword
	}
	b, err := unseal(data, password)
	if err != nil {
		return packet{}, err
	}
	var p packet
	if err := decode(b, &p); err != nil {
		return packet{}, err
	}
	d := p.Doc
	if d.DeviceID != id || !validDevice(id) || d.Revision == 0 || len(p.Clocks) != len(d.Items)+len(d.Deleted) {
		return packet{}, ErrFork
	}
	if err := d.validate(); err != nil {
		return packet{}, err
	}
	for device, v := range d.Seen {
		if !validDevice(device) || v == 0 {
			return packet{}, ErrFork
		}
	}
	check := func(key string) bool {
		c := p.Clocks[key]
		if len(c) < 1 || len(c) > maxDevices || c[id] > d.Revision {
			return false
		}
		for device, n := range c {
			if !validDevice(device) || n == 0 || n >= 1<<62 {
				return false
			}
		}
		return true
	}
	for _, i := range d.Items {
		if !check(i.Key()) {
			return packet{}, ErrFork
		}
	}
	for _, k := range d.Deleted {
		i := emptyItem(k)
		if i.Section() == "" || i.ID == "" || !slices.Contains(d.Sections, i.Section()) || !check(k) {
			return packet{}, ErrFork
		}
	}
	return p, nil
}

func emptyItem(key string) Item {
	kind, id, _ := strings.Cut(key, "/")
	return Item{Kind: kind, ID: id}
}

type prior struct {
	Value Item
	Stamp clock
}
type entry struct {
	Wire     Item
	Stamp    clock
	Removed  bool
	LocalKey string
	Hash     string
	Pending  bool
	From     string
	Trail    []prior
	// A one-way source will never see the receiver’s local clock. Keep
	// its accepted version until the next real local edit.
	Follow clock
}

type head struct {
	Revision uint64
	Digest   string
	Platform string
}

type syncState struct {
	Device        string
	Counter       uint64
	Sent          head
	LastBody      string
	Peers         map[string]head
	Entries       map[string]*entry
	LastConfig    Data
	LegacyProfile string
	Sections      []string
	// The folder PIN is checked with a random salt on each unlock.
	Salt, Verifier []byte
}

func (s *syncState) revision() uint64 { return s.Counter + 1 }

func (e *entry) remember() {
	if e.Removed || e.Wire.Kind != "term" || len(e.Wire.Value) == 0 {
		return
	}
	e.Trail = append(e.Trail, prior{e.Wire, e.Stamp})
	if len(e.Trail) > MaxVersions {
		e.Trail = slices.Clone(e.Trail[len(e.Trail)-MaxVersions:])
	}
}

func (e *entry) shared(c clock) word {
	for n := len(e.Trail) - 1; n >= 0; n-- {
		if c.covers(e.Trail[n].Stamp) {
			return as[word](e.Trail[n].Value.Value)
		}
	}
	return word{}
}

func relative[T comparable](left, right, base T, known bool) (T, bool) {
	if left == right || known && right == base {
		return left, true
	}
	if known && left == base {
		return right, true
	}
	return left, false
}

// Independent alias additions are a set union. An alias explicitly removed
// from a known common version is not brought back by an unrelated edit.
func mergeWord(a, b word, base word) (word, bool) {
	known := base.Term != ""
	name, ok := relative(a.Term, b.Term, base.Term, known)
	if !ok {
		if !known && fold(a.Term) == fold(b.Term) {
			name = min(a.Term, b.Term)
		} else {
			return word{}, false
		}
	}
	enabled, ok := relative(a.Enabled, b.Enabled, base.Enabled, known)
	if !ok {
		return word{}, false
	}
	note, ok := relative(a.Note, b.Note, base.Note, known)
	if !ok {
		if !known && (a.Note == "" || b.Note == "") {
			note = a.Note + b.Note
		} else {
			return word{}, false
		}
	}
	has := func(list []string, s string) bool {
		return slices.ContainsFunc(list, func(v string) bool { return fold(v) == fold(s) })
	}
	all := slices.Concat(a.Aliases, b.Aliases)
	slices.Sort(all)
	all = aliasesTogether(name, all)
	if known {
		all = slices.DeleteFunc(all, func(s string) bool { return has(base.Aliases, s) && (!has(a.Aliases, s) || !has(b.Aliases, s)) })
	}
	return word{name, all, note, enabled}, true
}

func (s *syncState) change(e *entry, i Item, removed bool, stamp clock, from string) {
	e.remember()
	e.Follow = nil
	e.Wire = i
	e.Removed = removed
	e.Stamp = stamp
	e.From = from
	e.Pending = true
}

func (s *syncState) markLocal(e *entry, i Item, removed bool) {
	stamp := joinClock(e.Stamp, clock{s.Device: s.revision()})
	s.change(e, i, removed, stamp, "")
	e.Pending = false
	e.Hash = ""
}

func (s *syncState) outgoing(src Document) (packet, string, error) {
	p := packet{Doc: src, Clocks: map[string]clock{}}
	p.Doc.Items = nil
	p.Doc.ExportedAt = time.Time{}
	p.Doc.DeviceID = s.Device
	p.Doc.Revision = 0
	for _, key := range slices.Sorted(maps.Keys(s.Entries)) {
		e := s.Entries[key]
		if !slices.Contains(src.Sections, e.Wire.Section()) {
			continue
		}
		p.Clocks[key] = e.Stamp
		if e.Removed {
			p.Doc.Deleted = append(p.Doc.Deleted, key)
		} else {
			p.Doc.Items = append(p.Doc.Items, e.Wire)
		}
	}
	if err := p.Doc.validate(); err != nil {
		return packet{}, "", err
	}
	if len(marshal(p.Doc)) > MaxBytes {
		return packet{}, "", errors.New("configuration is too large")
	}
	// Acknowledgements and timestamps alone never generate another upload.
	body := digest(marshal(p))
	p.Doc.ExportedAt = time.Now().UTC()
	p.Doc.Revision = s.revision()
	p.Doc.Seen = map[string]uint64{}
	for id, h := range s.Peers {
		p.Doc.Seen[id] = h.Revision
	}
	return p, body, nil
}
