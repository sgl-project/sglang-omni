// Package i18n translates the UI. Messages are keyed by their English
// source text, as Apple's NSLocalizedString and Qt's tr() do:
//
//	ui.Button(c.Key("save"), i18n.T("Save"))
//	ui.Text(c, i18n.T("%d lines", len(lines)))
//	ui.Text(c, i18n.N(n, "%d line", "%d lines", n))
//	i18n.X("verb", "Record")  // same English, different translations
//
// so wrapping a string never changes the English UI, and missing
// translations fall back to English. Catalogs are JSON objects
// {source: translation} embedded from locales/<tag>.json, or from every
// locales/<tag>/*.json merged when the locale is split by area (zh-Hans
// is, to keep unrelated pull requests from conflicting on one file);
// en.json is empty by design.
//
// Supported locales are discovered dynamically from locales/, and BCP-47
// matching, native display names, and cardinal plural rules are locale-agnostic
// so adding a new locale requires only adding its catalog files.
//
// TestKeyParity (parity_test.go) scans every non-test .go file for T/N/X
// calls with literal messages, and fails when any installed non-English
// locale lacks one, keeps one nothing uses, or changes its format verbs (a
// translation may reorder them with %[2]s). Every function is safe from any
// goroutine; switching the locale takes effect at the next build pass (the
// shell rebuilds the native menu itself).
//
// Imports: standard library and golang.org/x/text only (nothing internal).
package i18n

import (
	"embed"
	"encoding/json"
	"fmt"
	"io/fs"
	"runtime"
	"slices"
	"sort"
	"strings"
	"sync/atomic"
	"unicode"
	"unicode/utf8"

	"golang.org/x/text/language"
	"golang.org/x/text/language/display"
)

//go:embed locales
var localeFS embed.FS

// catalog is one locale's messages.
type catalog struct {
	tag      string
	messages map[string]string
	sources  map[string]string // translation → English source, for Source
}

var (
	supportedLocales = discoverLocales(localeFS)
	current          atomic.Pointer[catalog]
)

func init() { SetLocale("en") }

// discoverLocales finds every locale installed under locales/ (<tag>.json or
// <tag>/), returning English first followed by the remaining tags sorted.
func discoverLocales(fsys fs.FS) []string {
	entries, err := fs.ReadDir(fsys, "locales")
	if err != nil {
		return []string{"en"}
	}
	seen := map[string]bool{}
	var out []string
	for _, e := range entries {
		name := e.Name()
		if strings.HasPrefix(name, ".") {
			continue
		}
		tag := ""
		if e.IsDir() {
			tag = name
		} else if strings.HasSuffix(name, ".json") {
			tag = strings.TrimSuffix(name, ".json")
		}
		if tag != "" && !seen[tag] {
			seen[tag] = true
			out = append(out, tag)
		}
	}
	if !seen["en"] {
		out = append(out, "en")
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i] == "en" {
			return true
		}
		if out[j] == "en" {
			return false
		}
		return out[i] < out[j]
	})
	return out
}

// Supported lists the UI languages installed under locales/, as BCP-47 tags,
// English first.
func Supported() []string { return slices.Clone(supportedLocales) }

// Name is the native display name of a BCP-47 language tag as a language
// picker shows it ("English", "简体中文", "繁體中文", "日本語", "Español", ...),
// or the raw tag when unknown.
func Name(tag string) string {
	trimmed := strings.TrimSpace(tag)
	if trimmed == "" {
		return tag
	}
	norm := strings.ReplaceAll(trimmed, "_", "-")
	lower := strings.ToLower(norm)
	switch lower {
	case "zh-hans":
		return "简体中文"
	case "zh-hant":
		return "繁體中文"
	}
	parsed, err := language.Parse(norm)
	if err != nil || parsed == language.Und {
		return tag
	}
	base, conf := parsed.Base()
	if conf == language.No || base.String() == "und" {
		return tag
	}
	native := display.Self.Name(parsed)
	if native == "" || strings.EqualFold(native, trimmed) || strings.EqualFold(native, norm) {
		return tag
	}
	r, size := utf8.DecodeRuneInString(native)
	if r == utf8.RuneError {
		return native
	}
	return string(unicode.ToTitle(r)) + native[size:]
}

// Locale returns the active tag.
func Locale() string { return current.Load().tag }

// SetLocale activates the catalog for tag (Match(tag) when tag is not
// supported exactly) and returns the tag in use.
func SetLocale(tag string) string {
	tag = Match(tag)
	current.Store(newCatalog(tag))
	return tag
}

// Translator reads messages for one explicit locale without changing the
// process-wide catalog used by views.
type Translator struct {
	catalog *catalog
}

func NewTranslator(tag string) *Translator {
	return &Translator{catalog: newCatalog(Match(tag))}
}

func CurrentTranslator() *Translator {
	return &Translator{catalog: current.Load()}
}

func (t *Translator) Locale() string {
	return t.catalog.tag
}

func (t *Translator) T(msg string, args ...any) string {
	if translated, ok := t.catalog.messages[msg]; ok && translated != "" {
		msg = translated
	}
	return format(msg, args)
}

// X translates msg in a context using the translator's locale.
func (t *Translator) X(context, msg string, args ...any) string {
	if translated, ok := t.catalog.messages[context+"\x04"+msg]; ok {
		return format(translated, args)
	}
	return format(msg, args)
}

// useSingular applies CLDR cardinal singular selection by primary language
// subtag so N works across English, CJK, Romance, Indic, and Slavic locales.
func useSingular(locale string, n int) bool {
	primary, _, _ := strings.Cut(strings.ToLower(strings.ReplaceAll(locale, "_", "-")), "-")
	switch primary {
	case "zh", "ja", "ko", "vi", "th", "id", "ms":
		return false
	case "fr", "hi", "fa", "bn", "gu", "kn", "mr", "pa":
		return n == 0 || n == 1
	case "ru", "uk", "be", "sr", "hr", "bs":
		abs := n
		if abs < 0 {
			abs = -abs
		}
		return abs%10 == 1 && abs%100 != 11
	default:
		return n == 1
	}
}

func (t *Translator) N(n int, one, other string, args ...any) string {
	msg := other
	if useSingular(t.Locale(), n) {
		msg = one
	}
	if translated, ok := t.catalog.messages[msg]; ok && translated != "" {
		msg = translated
	}
	return format(msg, args)
}

func newCatalog(tag string) *catalog {
	messages, err := readMessages(localeFS, tag)
	if err != nil {
		panic("i18n: " + err.Error())
	}
	c := &catalog{tag: tag, messages: messages}
	c.sources = make(map[string]string, len(c.messages))
	for key, translated := range c.messages {
		if _, msg, ok := strings.Cut(key, "\x04"); ok {
			key = msg
		}
		c.sources[translated] = key
	}
	return c
}

// readMessages merges a locale's catalog in fsys: locales/<tag>.json
// when it exists, then every locales/<tag>/*.json in name order. A key
// in two files is an error.
func readMessages(fsys fs.FS, tag string) (map[string]string, error) {
	var names []string
	if _, err := fs.Stat(fsys, "locales/"+tag+".json"); err == nil {
		names = append(names, "locales/"+tag+".json")
	}
	if entries, err := fs.ReadDir(fsys, "locales/"+tag); err == nil {
		for _, e := range entries {
			if !e.IsDir() && strings.HasSuffix(e.Name(), ".json") {
				names = append(names, "locales/"+tag+"/"+e.Name())
			}
		}
	}
	messages := map[string]string{}
	for _, name := range names {
		data, err := fs.ReadFile(fsys, name)
		if err != nil {
			return nil, err
		}
		m := map[string]string{}
		if err := json.Unmarshal(data, &m); err != nil {
			return nil, fmt.Errorf("%s: %w", name, err)
		}
		for key, translated := range m {
			if _, dup := messages[key]; dup {
				return nil, fmt.Errorf("%s: %q is in another catalog file too", name, key)
			}
			messages[key] = translated
		}
	}
	return messages, nil
}

// Match maps a system or user locale ("zh-CN", "zh_Hans_CN", "ja-JP", "en-GB")
// to the closest supported tag, English when none is close.
func Match(tag string) string {
	return matchTag(tag, supportedLocales)
}

// MatchPreferred picks the first supported tag matched by tags in preference
// order, falling back to English when none match.
func MatchPreferred(tags []string) string {
	return matchPreferred(tags, supportedLocales)
}

func matchPreferred(tags []string, supported []string) string {
	for _, tag := range tags {
		if matched, ok := matchTagStrict(tag, supported); ok {
			return matched
		}
	}
	return "en"
}

func matchTag(tag string, supported []string) string {
	if matched, ok := matchTagStrict(tag, supported); ok {
		return matched
	}
	return "en"
}

// matchTagStrict resolves tag against supported without falling back to "en"
// unless tag itself matches English.
func matchTagStrict(tag string, supported []string) (string, bool) {
	t := strings.ToLower(strings.TrimSpace(strings.ReplaceAll(tag, "_", "-")))
	if t == "" {
		return "", false
	}
	for _, s := range supported {
		if strings.EqualFold(s, t) {
			return s, true
		}
	}
	// Chinese script/region normalization: only match a script variant if installed.
	if t == "zh" || strings.HasPrefix(t, "zh-hans") || t == "zh-cn" || strings.HasPrefix(t, "zh-cn-") || t == "zh-sg" || strings.HasPrefix(t, "zh-sg-") {
		for _, s := range supported {
			if strings.EqualFold(s, "zh-Hans") {
				return s, true
			}
		}
		return "", false
	}
	if strings.HasPrefix(t, "zh-hant") || t == "zh-tw" || strings.HasPrefix(t, "zh-tw-") || t == "zh-hk" || strings.HasPrefix(t, "zh-hk-") || t == "zh-mo" || strings.HasPrefix(t, "zh-mo-") {
		for _, s := range supported {
			if strings.EqualFold(s, "zh-Hant") {
				return s, true
			}
		}
		return "", false
	}
	primary, _, _ := strings.Cut(t, "-")
	if primary == "zh" {
		return "", false
	}
	for _, s := range supported {
		if strings.EqualFold(s, primary) {
			return s, true
		}
	}
	return "", false
}

// T translates msg and, when args are given, formats it with fmt.Sprintf.
func T(msg string, args ...any) string {
	return format(lookup(msg), args)
}

// Platform translates the Windows source on Windows and the macOS source
// elsewhere. Both sources must be literals, so key parity checks both.
func Platform(mac, windows string, args ...any) string {
	if runtime.GOOS == "windows" {
		return T(windows, args...)
	}
	return T(mac, args...)
}

// X translates msg in a context, for one English text that needs two
// translations; the catalog key is "context\x04msg" (gettext's convention).
func X(context, msg string, args ...any) string {
	if s, ok := current.Load().messages[context+"\x04"+msg]; ok {
		return format(s, args)
	}
	return format(msg, args)
}

// N picks the singular (one) or plural (other) English source for n by the
// active locale's plural rule, translates it and formats it with args.
func N(n int, one, other string, args ...any) string {
	msg := other
	if useSingular(Locale(), n) {
		msg = one
	}
	return format(lookup(msg), args)
}

// PlatformFor is Platform with an explicit translator (view-state
// builders: no global locale reads).
func PlatformFor(translator *Translator, mac, windows string, args ...any) string {
	if runtime.GOOS == "windows" {
		return translator.T(windows, args...)
	}
	return translator.T(mac, args...)
}

// PlatformNFor is PlatformN with an explicit translator.
func PlatformNFor(translator *Translator, n int, macOne, macOther, windowsOne, windowsOther string, args ...any) string {
	if runtime.GOOS == "windows" {
		return translator.N(n, windowsOne, windowsOther, args...)
	}
	return translator.N(n, macOne, macOther, args...)
}

// PlatformN is N with platform-specific singular and plural sources.
func PlatformN(n int, macOne, macOther, windowsOne, windowsOther string, args ...any) string {
	if runtime.GOOS == "windows" {
		return N(n, windowsOne, windowsOther, args...)
	}
	return N(n, macOne, macOther, args...)
}

// Source is the English source of s, a translation T or X returned in the
// active locale without arguments, or "" (English, or not a translation):
// so a search finds a localized label by its English name too.
func Source(s string) string { return current.Load().sources[s] }

func lookup(msg string) string {
	if s, ok := current.Load().messages[msg]; ok && s != "" {
		return s
	}
	return msg
}

func format(s string, args []any) string {
	if len(args) == 0 {
		return s
	}
	return fmt.Sprintf(s, args...)
}
