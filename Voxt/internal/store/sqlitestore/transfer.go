package sqlitestore

// Transfers use the data layout already on the device, including when a
// separate executable is working with an older app. Opening the input with
// Store.Open would migrate it and change files outside the user's selection.

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"slices"
	"strings"
	"time"

	"github.com/egoist/mygo/plugins/sqlite"
)

const (
	MaxTransferBytes = 32 << 20
	MaxTransferTerms = 100000
	maxProfiles      = 1000
)

var ErrChanged = errors.New("the destination changed since the preview, review it again")

type TransferProfile struct {
	ID     string
	Name   string
	Active bool
}

type TransferTerm struct {
	Profile string
	ID      string
	Term    string
	Aliases []string
	Note    string
	Enabled bool
	Created int64
	Updated int64
}

// TransferData never includes audio, transcripts, sessions, notifications,
// model files or OS credentials. raw is a local optimistic concurrency token.
type TransferData struct {
	Version  int
	Docs     map[string]string
	Profiles []TransferProfile
	Terms    []TransferTerm
	raw      string
}

func (d TransferData) Clone() TransferData {
	out := d
	out.Docs = make(map[string]string, len(d.Docs))
	for k, v := range d.Docs {
		out.Docs[k] = v
	}
	out.Profiles = slices.Clone(d.Profiles)
	out.Terms = slices.Clone(d.Terms)
	for i := range out.Terms {
		out.Terms[i].Aliases = slices.Clone(out.Terms[i].Aliases)
	}
	return out
}

// One statement observes a single read snapshot, including committed WAL
// pages. Use exactly the same projection inside the write transaction.
func transferQuery(version int) string {
	profile, profiles := "'default'", ""
	if version >= 11 {
		profile = "profile_id"
		profiles = ` UNION ALL SELECT 1,id,name,active,NULL,NULL,NULL,NULL,NULL FROM dictionary_profiles`
	}
	return `SELECT json_group_array(json_array(k,a,b,c,d,e,f,g,h)) FROM (
        SELECT 0 AS k,key AS a,doc AS b,updated_at AS c,NULL AS d,NULL AS e,NULL AS f,NULL AS g,NULL AS h
        FROM documents WHERE key IN ('settings:app','appctx:rules','snippets:list')` + profiles +
		` UNION ALL SELECT 2,` + profile + `,id,term,aliases,note,enabled,created_at,updated_at
        FROM dictionary_terms ORDER BY 1,2,3)`
}

func existingDB(ctx context.Context, path string, write bool) (*sqlite.DB, error) {
	info, err := os.Lstat(path)
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() || info.Size() < 100 {
		return nil, errors.New("expected a regular SQLite database")
	}
	db, err := sqlite.Open(ctx, path, sqlite.OpenOptions{ReadOnly: !write})
	if err != nil {
		return nil, err
	}
	if _, err = db.Query(ctx, "PRAGMA trusted_schema=OFF"); err != nil {
		db.Close()
		return nil, err
	}
	return db, nil
}

func ReadTransfer(ctx context.Context, path string) (TransferData, error) {
	var x TransferData
	db, err := existingDB(ctx, path, false)
	if err != nil {
		return x, err
	}
	defer db.Close()
	version, err := userVersion(ctx, db)
	if err != nil {
		return x, err
	}
	if version < 1 || version > Version() {
		return x, fmt.Errorf("unsupported Voxt database version %d", version)
	}
	if err = checkTransferTables(ctx, db, version); err != nil {
		return x, err
	}
	rows, err := db.Query(ctx, `SELECT count(*),total(length(CAST(term AS blob))+length(CAST(aliases AS blob))+length(CAST(note AS blob))+length(CAST(id AS blob))+48),
        (SELECT total(length(CAST(doc AS blob))) FROM documents WHERE key IN ('settings:app','appctx:rules','snippets:list')) FROM dictionary_terms`)
	if err != nil {
		return x, err
	}
	row := rows.Values[0]
	if asInt(row[0]) > MaxTransferTerms || row[1].(float64)+row[2].(float64) > MaxTransferBytes {
		return x, errors.New("configuration exceeds the size limit")
	}
	if version >= 11 {
		rows, err = db.Query(ctx, "SELECT count(*),total(length(CAST(name AS blob))+length(CAST(id AS blob))) FROM dictionary_profiles")
		if err != nil {
			return x, err
		}
		if asInt(rows.Values[0][0]) > maxProfiles || rows.Values[0][1].(float64) > 1<<20 {
			return x, errors.New("dictionary profile limit exceeded")
		}
	}
	rows, err = db.Query(ctx, transferQuery(version))
	if err != nil {
		return x, err
	}
	x.raw = asString(rows.Values[0][0])
	if len(x.raw) > MaxTransferBytes*2 {
		return x, errors.New("configuration exceeds the size limit")
	}
	x.Version = version
	x.Docs = map[string]string{}
	if version < 11 {
		x.Profiles = []TransferProfile{{"default", "Default", true}}
	}
	var records [][]json.RawMessage
	if err = json.Unmarshal([]byte(x.raw), &records); err != nil {
		return x, err
	}
	for _, r := range records {
		if len(r) != 9 {
			return x, errors.New("invalid configuration row")
		}
		switch string(r[0]) {
		case "0":
			var key, doc string
			if !rowFields(r[1:], &key, &doc) || !json.Valid([]byte(doc)) {
				return x, errors.New("invalid Voxt JSON document")
			}
			x.Docs[key] = doc
		case "1":
			var p TransferProfile
			var active int
			if !rowFields(r[1:], &p.ID, &p.Name, &active) || (active != 0 && active != 1) {
				return x, errors.New("invalid profile")
			}
			p.Active = active == 1
			x.Profiles = append(x.Profiles, p)
		case "2":
			var t TransferTerm
			var aliases string
			var enabled int
			if !rowFields(r[1:], &t.Profile, &t.ID, &t.Term, &aliases, &t.Note, &enabled, &t.Created, &t.Updated) ||
				(enabled != 0 && enabled != 1) || json.Unmarshal([]byte(aliases), &t.Aliases) != nil {
				return x, errors.New("invalid dictionary entry")
			}
			t.Enabled = enabled == 1
			x.Terms = append(x.Terms, t)
		}
	}
	return x, x.validate()
}

func rowFields(r []json.RawMessage, dest ...any) bool {
	for i, d := range dest {
		if string(r[i]) == "null" || json.Unmarshal(r[i], d) != nil {
			return false
		}
	}
	return true
}

func (x TransferData) validate() error {
	profiles := map[string]bool{}
	active := 0
	if len(x.Terms) > MaxTransferTerms || len(x.Profiles) > maxProfiles {
		return errors.New("dictionary too large")
	}
	for _, p := range x.Profiles {
		if validID(p.ID) != nil || profiles[p.ID] || strings.TrimSpace(p.Name) == "" {
			return errors.New("invalid or duplicate profile")
		}
		profiles[p.ID] = true
		if p.Active {
			active++
		}
	}
	if active != 1 || (x.Version < 11 && (len(x.Profiles) != 1 || !profiles["default"])) {
		return errors.New("expected one active dictionary")
	}
	ids := map[[2]string]bool{}
	for _, t := range x.Terms {
		k := [2]string{t.Profile, t.ID}
		if !profiles[t.Profile] || validID(t.ID) != nil || ids[k] || strings.TrimSpace(t.Term) == "" {
			return errors.New("invalid or duplicate term")
		}
		ids[k] = true
	}
	for k, v := range x.Docs {
		if (k != "settings:app" && k != "appctx:rules" && k != "snippets:list") || !json.Valid([]byte(v)) {
			return errors.New("invalid document")
		}
	}
	return nil
}

// ApplyTransfer changes only the selected documents and dictionary rows.
// The database connection is dedicated to this batch. The CHECK constraint
// forces a rollback if the preview is stale, even when a writer won the race
// between reading the preview and acquiring BEGIN IMMEDIATE.
func ApplyTransfer(ctx context.Context, path string, before, after TransferData) error {
	if before.raw == "" || before.Version != after.Version {
		return ErrChanged
	}
	if err := after.validate(); err != nil {
		return err
	}
	db, err := existingDB(ctx, path, true)
	if err != nil {
		return err
	}
	defer db.Close()
	if err = checkTransferTables(ctx, db, before.Version); err != nil {
		return err
	}
	stmts := []sqlite.Statement{
		{SQL: "CREATE TEMP TABLE transfer_guard (unchanged INTEGER NOT NULL CONSTRAINT transfer_stale CHECK(unchanged=1))"},
		{SQL: "INSERT INTO transfer_guard SELECT ((" + transferQuery(before.Version) + ")=? AND (SELECT user_version FROM pragma_user_version)=?)", Args: []any{before.raw, before.Version}},
	}
	add := func(s string, args ...any) { stmts = append(stmts, sqlite.Statement{SQL: s, Args: args}) }
	for _, k := range []string{"settings:app", "appctx:rules", "snippets:list"} {
		if before.Docs[k] == after.Docs[k] {
			continue
		}
		if v, ok := after.Docs[k]; ok {
			add(`INSERT INTO documents(key,doc,updated_at) VALUES(?,?,?) ON CONFLICT(key) DO UPDATE SET doc=excluded.doc,updated_at=excluded.updated_at`, k, v, time.Now().UnixMilli())
		} else {
			add("DELETE FROM documents WHERE key=?", k)
		}
	}
	dictionaryBatch(before, after, add)
	_, err = db.Transaction(ctx, stmts)
	if err != nil && strings.Contains(err.Error(), "transfer_stale") {
		return ErrChanged
	}
	return err
}

func dictionaryBatch(old, next TransferData, add func(string, ...any)) {
	// Delete changed rows first so swaps of two spellings do not trip
	// uniqueness constraints. Never address a term by a foreign ID alone.
	key := func(t TransferTerm) [2]string { return [2]string{t.Profile, t.ID} }
	identical := func(a, b TransferTerm) bool {
		return a.Profile == b.Profile && a.ID == b.ID && a.Term == b.Term && a.Enabled == b.Enabled && a.Note == b.Note && slices.Equal(a.Aliases, b.Aliases) && a.Created == b.Created && a.Updated == b.Updated
	}
	prev, now := map[[2]string]TransferTerm{}, map[[2]string]TransferTerm{}
	for _, t := range old.Terms {
		prev[key(t)] = t
	}
	for _, t := range next.Terms {
		now[key(t)] = t
	}
	profiled := old.Version >= 11
	for _, t := range old.Terms {
		if identical(now[key(t)], t) {
			continue
		}
		if profiled {
			add("DELETE FROM dictionary_terms WHERE profile_id=? AND id=?", t.Profile, t.ID)
		} else {
			add("DELETE FROM dictionary_terms WHERE id=?", t.ID)
		}
	}
	if profiled && !slices.Equal(old.Profiles, next.Profiles) {
		for _, p := range old.Profiles {
			if !slices.ContainsFunc(next.Profiles, func(q TransferProfile) bool { return q.ID == p.ID }) {
				add("DELETE FROM dictionary_profiles WHERE id=?", p.ID)
			}
		}
		add("UPDATE dictionary_profiles SET active=0, name='transfer-' || hex(randomblob(16))")
		for _, p := range next.Profiles {
			add(`INSERT INTO dictionary_profiles(id,name,active) VALUES(?,?,?) ON CONFLICT(id) DO UPDATE SET name=excluded.name,active=excluded.active`, p.ID, p.Name, p.Active)
		}
	}
	for _, t := range next.Terms {
		if identical(prev[key(t)], t) {
			continue
		}
		aliases := t.Aliases
		if aliases == nil {
			aliases = []string{}
		}
		b, _ := json.Marshal(aliases) // Only strings.
		args := []any{t.ID, t.Term, string(b), t.Note, t.Enabled, t.Created, t.Updated}
		cols := "id,term,aliases,note,enabled,created_at,updated_at"
		values := "?,?,?,?,?,?,?"
		if profiled {
			cols = "profile_id," + cols
			values = "?," + values
			args = append([]any{t.Profile}, args...)
		}
		add("INSERT INTO dictionary_terms("+cols+") VALUES("+values+")", args...)
	}
}
