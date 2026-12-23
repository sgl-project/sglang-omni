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
	Version *int     `json:"version"`
	Groups  *[]Group `json:"groups"`
}

// ParseStrict validates a command-line or agent-supplied App enhancement
// rules document. Unlike Parse, which tolerates older or partial documents
// on startup, ParseStrict rejects invalid UTF-8, empty files, unknown
// fields, unsupported versions, missing or duplicate group IDs, and
// invalid app bundle IDs, website rules, auto keys, or clean-up overrides.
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
	if raw.Version != nil && *raw.Version != Version {
		return Rules{Version: Version}, fmt.Errorf("appctx: unsupported rules version %d (want %d)", *raw.Version, Version)
	}
	seen := make(map[string]bool, len(*raw.Groups))
	groups := make([]Group, 0, len(*raw.Groups))
	for i, g := range *raw.Groups {
		if g.ID == "" || strings.TrimSpace(g.ID) != g.ID {
			return Rules{Version: Version}, fmt.Errorf("appctx: group %d has an invalid id", i+1)
		}
		if seen[g.ID] {
			return Rules{Version: Version}, fmt.Errorf("appctx: duplicate group id %q", g.ID)
		}
		seen[g.ID] = true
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
