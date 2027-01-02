package appctx

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strings"
	"unicode/utf8"
)

type rawRules struct {
	Version json.RawMessage `json:"version"`
	Groups  *[]rawGroup     `json:"groups"`
}

type rawGroup struct {
	ID                string       `json:"id"`
	Name              string       `json:"name"`
	Enabled           *bool        `json:"enabled"`
	Prompt            string       `json:"prompt"`
	Apps              []App        `json:"apps"`
	URLs              []string     `json:"urls"`
	AutoKey           string       `json:"autoKey"`
	Features          *rawFeatures `json:"features"`
	TranscribeCleanup Cleanup      `json:"transcribeCleanup"`
}

type rawFeatures struct {
	Transcribe json.RawMessage `json:"transcribe"`
	Translate  json.RawMessage `json:"translate"`
	Rewrite    json.RawMessage `json:"rewrite"`
}

// ParseStrict validates a command-line or agent-supplied App enhancement
// rules document. Unlike Parse, which tolerates older or partial documents
// on startup, ParseStrict rejects invalid UTF-8, empty files, unknown
// fields, unsupported versions, missing or duplicate group IDs, missing
// enabled or features fields, and invalid app bundle IDs, website rules,
// auto keys, or clean-up overrides.
func ParseStrict(data []byte) (Rules, error) {
	if !utf8.Valid(data) {
		return Rules{Version: Version}, errors.New("appctx: the file is not UTF-8 text")
	}
	if len(bytes.TrimSpace(data)) == 0 {
		return Rules{Version: Version}, errors.New("appctx: the file is empty")
	}
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	var raw rawRules
	if err := dec.Decode(&raw); err != nil {
		return Rules{Version: Version}, fmt.Errorf("appctx: %w", err)
	}
	var extra any
	if err := dec.Decode(&extra); err != io.EOF {
		return Rules{Version: Version}, errors.New("appctx: unexpected trailing data after the JSON object")
	}
	if raw.Groups == nil {
		return Rules{Version: Version}, errors.New("appctx: the file must be a JSON object with a groups array")
	}
	if len(raw.Version) > 0 {
		if bytes.Equal(bytes.TrimSpace(raw.Version), []byte("null")) {
			return Rules{Version: Version}, fmt.Errorf("appctx: unsupported rules version null (want %d)", Version)
		}
		var v int
		if err := json.Unmarshal(raw.Version, &v); err != nil {
			return Rules{Version: Version}, fmt.Errorf("appctx: invalid rules version: %w", err)
		}
		if v != Version {
			return Rules{Version: Version}, fmt.Errorf("appctx: unsupported rules version %d (want %d)", v, Version)
		}
	}
	seen := make(map[string]bool, len(*raw.Groups))
	var groups []Group
	if len(*raw.Groups) > 0 {
		groups = make([]Group, 0, len(*raw.Groups))
	}
	for i, rg := range *raw.Groups {
		if !validGroupID(rg.ID) {
			return Rules{Version: Version}, fmt.Errorf("appctx: group %d has an invalid id", i+1)
		}
		if seen[rg.ID] {
			return Rules{Version: Version}, fmt.Errorf("appctx: duplicate group id %q", rg.ID)
		}
		seen[rg.ID] = true
		if rg.Enabled == nil {
			return Rules{Version: Version}, fmt.Errorf("appctx: group %q must set enabled", rg.ID)
		}
		if rg.Features == nil {
			return Rules{Version: Version}, fmt.Errorf("appctx: group %q must set features", rg.ID)
		}
		features, err := rg.Features.parse(rg.ID)
		if err != nil {
			return Rules{Version: Version}, err
		}
		g := Group{
			ID:                rg.ID,
			Name:              rg.Name,
			Enabled:           *rg.Enabled,
			Prompt:            rg.Prompt,
			Apps:              rg.Apps,
			URLs:              rg.URLs,
			AutoKey:           rg.AutoKey,
			Features:          features,
			TranscribeCleanup: rg.TranscribeCleanup,
		}
		if g.TranscribeCleanup != CleanupDefault && g.TranscribeCleanup != CleanupOn && g.TranscribeCleanup != CleanupOff {
			return Rules{Version: Version}, fmt.Errorf("appctx: group %q has an unknown transcribeCleanup %q", g.ID, g.TranscribeCleanup)
		}
		for _, a := range g.Apps {
			id := strings.TrimSpace(a.BundleID)
			if id == "" || strings.ContainsAny(id, " /") {
				return Rules{Version: Version}, fmt.Errorf("appctx: group %q has an invalid app bundleId %q", g.ID, a.BundleID)
			}
		}
		for _, u := range g.URLs {
			if err := CheckPattern(u); err != nil {
				return Rules{Version: Version}, fmt.Errorf("appctx: group %q has an invalid website rule %q: %w", g.ID, u, err)
			}
		}
		if strings.TrimSpace(g.AutoKey) != "" {
			if _, err := ParseAutoKey(g.AutoKey); err != nil {
				return Rules{Version: Version}, fmt.Errorf("appctx: group %q has an invalid autoKey %q: %w", g.ID, g.AutoKey, err)
			}
			g.AutoKey = CanonicalAutoKey(g.AutoKey)
		}
		groups = append(groups, g.Normalized())
	}
	return Rules{Version: Version, Groups: groups}, nil
}

// Format encodes r as indented, unescaped UTF-8 JSON with a trailing newline.
func Format(r Rules) ([]byte, error) {
	r = r.Normalized()
	r.Version = Version
	if r.Groups == nil {
		r.Groups = []Group{}
	}
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	enc.SetIndent("", "  ")
	if err := enc.Encode(r); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

// Merge updates matching groups in base in place (preserving group order)
// and appends new groups from incoming. Other groups in base are kept.
func Merge(base, incoming Rules) (merged Rules, added, updated int) {
	normBase := base.Normalized()
	groups := make([]Group, 0, len(normBase.Groups)+len(incoming.Groups))
	index := make(map[string]int, len(normBase.Groups))
	for _, g := range normBase.Groups {
		index[g.ID] = len(groups)
		groups = append(groups, cloneGroup(g))
	}
	for _, g := range incoming.Normalized().Groups {
		copyGroup := cloneGroup(g)
		if idx, ok := index[copyGroup.ID]; ok {
			groups[idx] = copyGroup
			updated++
		} else {
			index[copyGroup.ID] = len(groups)
			groups = append(groups, copyGroup)
			added++
		}
	}
	return Rules{Version: Version, Groups: groups}, added, updated
}

func cloneGroup(g Group) Group {
	if g.Apps != nil {
		g.Apps = append([]App(nil), g.Apps...)
	}
	if g.URLs != nil {
		g.URLs = append([]string(nil), g.URLs...)
	}
	return g
}

// validGroupID matches settings transfer's record ID rules (internal/transfer)
// plus trimmed non-empty strings so CLI-created groups never break export/sync.
func validGroupID(id string) bool {
	return len(id) > 0 && len(id) <= 250 && strings.TrimSpace(id) == id &&
		id != "." && id != ".." && !strings.ContainsAny(id, "/\\\x00\r\n")
}

func (f rawFeatures) parse(groupID string) (Features, error) {
	transcribe, err := parseOptionalBool(f.Transcribe, groupID, "transcribe")
	if err != nil {
		return Features{}, err
	}
	translate, err := parseOptionalBool(f.Translate, groupID, "translate")
	if err != nil {
		return Features{}, err
	}
	rewrite, err := parseOptionalBool(f.Rewrite, groupID, "rewrite")
	if err != nil {
		return Features{}, err
	}
	return Features{Transcribe: transcribe, Translate: translate, Rewrite: rewrite}, nil
}

func parseOptionalBool(raw json.RawMessage, groupID, field string) (bool, error) {
	if len(raw) == 0 {
		return false, nil
	}
	if bytes.Equal(bytes.TrimSpace(raw), []byte("null")) {
		return false, fmt.Errorf("appctx: group %q features.%s must be a boolean", groupID, field)
	}
	var v bool
	if err := json.Unmarshal(raw, &v); err != nil {
		return false, fmt.Errorf("appctx: group %q features.%s must be a boolean: %w", groupID, field, err)
	}
	return v, nil
}
