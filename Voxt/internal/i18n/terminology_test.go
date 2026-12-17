package i18n

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"sort"
	"strconv"
	"strings"
	"testing"
)

// terminologySpec mirrors terminology.json, the cross-platform SSOT for Voxt's
// canonical product terms, multi-locale metadata, intentional divergences, and
// style rules enforced across Desktop (Go) and iOS (Swift) catalogs.
type terminologySpec struct {
	SchemaVersion        int                   `json:"schemaVersion"`
	EnglishSpelling      string                `json:"englishSpelling"`
	Locales              []localeSpec          `json:"locales"`
	Concepts             []conceptSpec         `json:"concepts"`
	SharedKeyDivergences []sharedKeyDivergence `json:"sharedKeyDivergences"`
	StyleRules           terminologyStyleRules `json:"styleRules"`
}

type localeSpec struct {
	Tag        string `json:"tag"`
	Name       string `json:"name"`
	Status     string `json:"status"` // "active" or "planned"
	PluralRule string `json:"pluralRule"`
}

type conceptSpec struct {
	ID                   string              `json:"id"`
	Scope                string              `json:"scope"` // "shared", "desktop", "ios"
	Meaning              string              `json:"meaning"`
	Canonical            map[string]string   `json:"canonical"`
	RequiredKeys         map[string][]string `json:"requiredKeys"`
	Forbidden            map[string][]string `json:"forbidden"`
	AllowForbiddenInKeys map[string][]string `json:"allowForbiddenInKeys"`
}

type sharedKeyDivergence struct {
	Key      string            `json:"key"`
	Locale   string            `json:"locale"`
	Catalogs map[string]string `json:"catalogs"`
	Reason   string            `json:"reason"`
}

type terminologyStyleRules struct {
	BannedBrands   []string                       `json:"bannedBrands"`
	BannedPatterns map[string][]bannedPatternRule `json:"bannedPatterns"`
	BannedLiterals map[string][]bannedLiteralRule `json:"bannedLiterals"`
}

type bannedPatternRule struct {
	Pattern     string   `json:"pattern"`
	Suggest     string   `json:"suggest"`
	Scope       string   `json:"scope"`
	Reason      string   `json:"reason"`
	AllowInKeys []string `json:"allowInKeys"`
}

type bannedLiteralRule struct {
	Literal     string   `json:"literal"`
	Suggest     string   `json:"suggest"`
	Scope       string   `json:"scope"`
	Reason      string   `json:"reason"`
	AllowInKeys []string `json:"allowInKeys"`
}

type platformCatalog struct {
	Name   string // "desktop", "ios_ui", "ios_keyboard"
	Locale string
	Scope  string // "desktop" or "ios"
	Values map[string]string
}

func loadTerminologySpec(t *testing.T) terminologySpec {
	t.Helper()
	data, err := os.ReadFile("terminology.json")
	if err != nil {
		t.Fatalf("read terminology.json: %v", err)
	}
	var spec terminologySpec
	if err := json.Unmarshal(data, &spec); err != nil {
		t.Fatalf("parse terminology.json: %v", err)
	}
	return spec
}

// parseAppleStrings parses a UTF-8 Apple Localizable.strings file and fails on
// malformed entries or duplicate keys (which PropertyListSerialization silently overwrites).
func parseAppleStrings(path string) (map[string]string, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	out := map[string]string{}
	s := string(raw)
	i := 0
	n := len(s)

	skipSpaceAndComments := func() error {
		for i < n {
			switch {
			case s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n':
				i++
			case i+1 < n && s[i] == '/' && s[i+1] == '/':
				i += 2
				for i < n && s[i] != '\n' {
					i++
				}
			case i+1 < n && s[i] == '/' && s[i+1] == '*':
				i += 2
				end := strings.Index(s[i:], "*/")
				if end < 0 {
					return fmt.Errorf("%s: unterminated block comment", path)
				}
				i += end + 2
			default:
				return nil
			}
		}
		return nil
	}

	readQuoted := func() (string, error) {
		if i >= n || s[i] != '"' {
			return "", fmt.Errorf("%s: expected '\"' at byte %d", path, i)
		}
		start := i
		i++
		for i < n {
			if s[i] == '\\' {
				i += 2
				continue
			}
			if s[i] == '"' {
				i++
				unquoted, err := strconv.Unquote(s[start:i])
				if err != nil {
					return "", fmt.Errorf("%s: invalid string literal %s: %w", path, s[start:i], err)
				}
				return unquoted, nil
			}
			i++
		}
		return "", fmt.Errorf("%s: unterminated string literal at byte %d", path, start)
	}

	for {
		if err := skipSpaceAndComments(); err != nil {
			return nil, err
		}
		if i >= n {
			break
		}
		key, err := readQuoted()
		if err != nil {
			return nil, err
		}
		if err := skipSpaceAndComments(); err != nil {
			return nil, err
		}
		if i >= n || s[i] != '=' {
			return nil, fmt.Errorf("%s: expected '=' after key %q", path, key)
		}
		i++
		if err := skipSpaceAndComments(); err != nil {
			return nil, err
		}
		val, err := readQuoted()
		if err != nil {
			return nil, err
		}
		if err := skipSpaceAndComments(); err != nil {
			return nil, err
		}
		if i >= n || s[i] != ';' {
			return nil, fmt.Errorf("%s: expected ';' after value for key %q", path, key)
		}
		i++
		if prev, dup := out[key]; dup {
			return nil, fmt.Errorf("%s: duplicate key %q (previous value %q, duplicate %q)", path, key, prev, val)
		}
		out[key] = val
	}
	return out, nil
}

func loadAllCatalogsForLocale(t *testing.T, locale string) []platformCatalog {
	t.Helper()
	var catalogs []platformCatalog

	if locale == "en" {
		// Desktop English source strings are the keys of the active non-English catalog (zh-Hans).
		zh := readLocale(t, "zh-Hans")
		enDesktop := make(map[string]string, len(zh))
		for k := range zh {
			msg := k
			if _, cut, ok := strings.Cut(k, "\x04"); ok {
				msg = cut
			}
			enDesktop[k] = msg
		}
		catalogs = append(catalogs, platformCatalog{
			Name:   "desktop",
			Locale: "en",
			Scope:  "desktop",
			Values: enDesktop,
		})
	} else {
		catalogs = append(catalogs, platformCatalog{
			Name:   "desktop",
			Locale: locale,
			Scope:  "desktop",
			Values: readLocale(t, locale),
		})
	}

	iosModules := []struct {
		name string
		rel  string
	}{
		{"ios_ui", filepath.Join(moduleRoot, "ios", "VoxtKit", "Sources", "VoxtUI", "Resources", locale+".lproj", "Localizable.strings")},
		{"ios_keyboard", filepath.Join(moduleRoot, "ios", "VoxtKit", "Sources", "VoxtKeyboard", "Resources", locale+".lproj", "Localizable.strings")},
	}
	for _, mod := range iosModules {
		m, err := parseAppleStrings(mod.rel)
		if err != nil {
			t.Fatalf("load %s (%s): %v", mod.name, locale, err)
		}
		catalogs = append(catalogs, platformCatalog{
			Name:   mod.name,
			Locale: locale,
			Scope:  "ios",
			Values: m,
		})
	}
	return catalogs
}

func scopeMatches(ruleScope, catalogScope string) bool {
	return ruleScope == "" || ruleScope == "shared" || ruleScope == catalogScope
}

// TestTerminologyAlignment enforces terminology.json across both Desktop (Go)
// and iOS (Swift) localization catalogs for every active locale.
func TestTerminologyAlignment(t *testing.T) {
	spec := loadTerminologySpec(t)
	if spec.SchemaVersion != 1 {
		t.Fatalf("unsupported schemaVersion %d", spec.SchemaVersion)
	}

	var activeLocales []string
	seenLocales := map[string]bool{}
	for _, loc := range spec.Locales {
		if loc.Tag == "" || loc.Name == "" {
			t.Errorf("locale entry missing tag or name: %+v", loc)
		}
		if seenLocales[loc.Tag] {
			t.Errorf("duplicate locale %q in terminology.json", loc.Tag)
		}
		seenLocales[loc.Tag] = true
		if loc.Status == "active" {
			activeLocales = append(activeLocales, loc.Tag)
		} else if loc.Status != "planned" {
			t.Errorf("locale %q has invalid status %q", loc.Tag, loc.Status)
		}
	}
	for _, tag := range Supported() {
		if !slices.Contains(activeLocales, tag) {
			t.Errorf("Supported() locale %q is not marked active in terminology.json", tag)
		}
	}

	// Load catalogs for every active locale.
	byLocale := map[string][]platformCatalog{}
	for _, loc := range activeLocales {
		byLocale[loc] = loadAllCatalogsForLocale(t, loc)
	}

	// 1. Validate canonical concepts and required keys.
	seenConcept := map[string]bool{}
	for _, c := range spec.Concepts {
		if c.ID == "" || c.Meaning == "" {
			t.Errorf("concept missing id or meaning: %+v", c)
		}
		if seenConcept[c.ID] {
			t.Errorf("duplicate concept id %q", c.ID)
		}
		seenConcept[c.ID] = true
		if c.Scope != "shared" && c.Scope != "desktop" && c.Scope != "ios" {
			t.Errorf("concept %q has invalid scope %q", c.ID, c.Scope)
		}

		for _, loc := range activeLocales {
			want, ok := c.Canonical[loc]
			if !ok || strings.TrimSpace(want) == "" {
				t.Errorf("concept %q missing canonical value for active locale %q", c.ID, loc)
				continue
			}
			cats := byLocale[loc]
			catByName := map[string]platformCatalog{}
			for _, cat := range cats {
				catByName[cat.Name] = cat
			}
			for catName, reqKeys := range c.RequiredKeys {
				cat, exists := catByName[catName]
				if !exists {
					t.Errorf("concept %q references unknown catalog %q", c.ID, catName)
					continue
				}
				for _, k := range reqKeys {
					got, found := cat.Values[k]
					if !found {
						t.Errorf("concept %q (%s/%s): required key %q missing", c.ID, catName, loc, k)
					} else if got != want {
						t.Errorf("concept %q (%s/%s): key %q = %q, want canonical %q", c.ID, catName, loc, k, got, want)
					}
				}
			}

			// Forbidden terms for this concept and locale.
			for _, bad := range c.Forbidden[loc] {
				for _, cat := range cats {
					if !scopeMatches(c.Scope, cat.Scope) {
						continue
					}
					allowed := c.AllowForbiddenInKeys[cat.Name]
					for k, v := range cat.Values {
						if slices.Contains(allowed, k) {
							continue
						}
						matched := false
						if loc == "en" {
							matched = strings.Contains(strings.ToLower(v), strings.ToLower(bad))
						} else {
							matched = strings.Contains(v, bad)
						}
						if matched {
							t.Errorf("concept %q (%s/%s): key %q contains forbidden %q (use %q instead): %q",
								c.ID, cat.Name, loc, k, bad, want, v)
						}
					}
				}
			}
		}
	}

	// 2. Style rules: banned brands, banned regex patterns (e.g. UK spelling), banned literals.
	for _, loc := range activeLocales {
		for _, cat := range byLocale[loc] {
			for k, v := range cat.Values {
				for _, brand := range spec.StyleRules.BannedBrands {
					if strings.Contains(k, brand) || strings.Contains(v, brand) {
						t.Errorf("banned brand %q in %s/%s key %q = %q", brand, cat.Name, loc, k, v)
					}
				}
			}
			for _, rule := range spec.StyleRules.BannedPatterns[loc] {
				if !scopeMatches(rule.Scope, cat.Scope) {
					continue
				}
				re := regexp.MustCompile("(?i)" + rule.Pattern)
				for k, v := range cat.Values {
					if slices.Contains(rule.AllowInKeys, k) {
						continue
					}
					if re.MatchString(v) {
						t.Errorf("style rule (%s/%s): key %q matches banned pattern %q (suggest %q; %s): %q",
							cat.Name, loc, k, rule.Pattern, rule.Suggest, rule.Reason, v)
					}
				}
			}
			for _, rule := range spec.StyleRules.BannedLiterals[loc] {
				if !scopeMatches(rule.Scope, cat.Scope) {
					continue
				}
				for k, v := range cat.Values {
					if slices.Contains(rule.AllowInKeys, k) {
						continue
					}
					if strings.Contains(v, rule.Literal) {
						t.Errorf("style rule (%s/%s): key %q contains banned %q (suggest %q; %s): %q",
							cat.Name, loc, k, rule.Literal, rule.Suggest, rule.Reason, v)
					}
				}
			}
		}
	}

	// 3. Cross-platform shared-key consistency with explicit, reasoned divergences.
	divIndex := map[string]sharedKeyDivergence{}
	usedDiv := map[string]bool{}
	for _, d := range spec.SharedKeyDivergences {
		if strings.TrimSpace(d.Reason) == "" {
			t.Errorf("sharedKeyDivergences[%q/%s] must include a non-empty reason", d.Key, d.Locale)
		}
		id := d.Locale + "\x00" + d.Key
		if _, dup := divIndex[id]; dup {
			t.Errorf("duplicate sharedKeyDivergences entry for %q (%s)", d.Key, d.Locale)
		}
		divIndex[id] = d
	}

	for _, loc := range activeLocales {
		if loc == "en" {
			continue
		}
		cats := byLocale[loc]
		// Map each English key -> catalogName -> translation.
		keyMap := map[string]map[string]string{}
		for _, cat := range cats {
			for k, v := range cat.Values {
				if keyMap[k] == nil {
					keyMap[k] = map[string]string{}
				}
				keyMap[k][cat.Name] = v
			}
		}
		var keys []string
		for k := range keyMap {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			entries := keyMap[k]
			if len(entries) < 2 {
				continue
			}
			uniq := map[string]bool{}
			for _, v := range entries {
				uniq[v] = true
			}
			id := loc + "\x00" + k
			if len(uniq) == 1 {
				if _, listed := divIndex[id]; listed {
					t.Errorf("stale sharedKeyDivergences entry for %q (%s): all catalogs now agree (%v)", k, loc, entries)
				}
				continue
			}
			div, ok := divIndex[id]
			if !ok {
				t.Errorf("cross-platform translation drift (%s) for shared key %q: %v (align them or register an intentional divergence with reason in terminology.json)", loc, k, entries)
				continue
			}
			usedDiv[id] = true
			for catName, actual := range entries {
				expected, ok := div.Catalogs[catName]
				if !ok || expected != actual {
					t.Errorf("sharedKeyDivergences[%q/%s] catalog %s = %q, expected %q", k, loc, catName, actual, expected)
				}
			}
		}
	}

	for id, d := range divIndex {
		if !slices.Contains(activeLocales, d.Locale) {
			continue
		}
		if !usedDiv[id] {
			t.Errorf("unused sharedKeyDivergences entry for %q (%s): key is no longer shared across diverging catalogs", d.Key, d.Locale)
		}
	}
}
