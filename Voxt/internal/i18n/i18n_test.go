package i18n

import (
	"bytes"
	"encoding/json"
	"io/fs"
	"maps"
	"runtime"
	"strings"
	"testing"
	"testing/fstest"
	"time"
)

func TestEnglishIsIdentity(t *testing.T) {
	SetLocale("en")
	if got := T("Settings"); got != "Settings" {
		t.Error(got)
	}
	if got := T("%d lines", 3); got != "3 lines" {
		t.Error(got)
	}
	if got := T("100%"); got != "100%" {
		t.Error("a message without args must not be formatted:", got)
	}
	if got := N(1, "%d line", "%d lines", 1); got != "1 line" {
		t.Error(got)
	}
	if got := N(2, "%d line", "%d lines", 2); got != "2 lines" {
		t.Error(got)
	}
	if got := X("verb", "Record"); got != "Record" {
		t.Error(got)
	}
	platformWant := "macOS"
	pluralWant := "1 Mac"
	if runtime.GOOS == "windows" {
		platformWant = "Windows"
		pluralWant = "1 PC"
	}
	if got := Platform("macOS", "Windows"); got != platformWant {
		t.Error(got)
	}
	if got := PlatformN(1, "%d Mac", "%d Macs", "%d PC", "%d PCs", 1); got != pluralWant {
		t.Error(got)
	}
}

func TestChinese(t *testing.T) {
	defer SetLocale("en")
	if got := SetLocale("zh_CN"); got != "zh-Hans" || Locale() != "zh-Hans" {
		t.Fatal(got)
	}
	if got := T("Settings"); got != "设置" {
		t.Error(got)
	}
	// Missing translations fall back to English.
	if got := T("A message nobody translated"); got != "A message nobody translated" {
		t.Error(got)
	}
	if got := N(1, "%d line", "%d lines", 1); got != "1 行" {
		t.Error("zh-Hans has no singular, so it uses the translation of other:", got)
	}
}

func TestTranslatorUsesExplicitLocale(t *testing.T) {
	defer SetLocale("en")
	SetLocale("en")
	translator := NewTranslator("zh-Hans")
	if got := translator.T("Settings"); got != "设置" {
		t.Errorf("explicit translation %q", got)
	}
	if got := translator.Locale(); got != "zh-Hans" {
		t.Errorf("translator locale %q", got)
	}
	if got := translator.N(1, "%d line", "%d lines", 1); got != "1 行" {
		t.Errorf("explicit plural translation %q", got)
	}
	if got := translator.X("list", ", "); got != "、" {
		t.Errorf("explicit context translation %q", got)
	}
	if got := translator.X("list", "missing"); got != "missing" {
		t.Errorf("explicit context fallback %q", got)
	}
	if got := translator.X("sound source", "Built-in"); got != "自带" {
		t.Errorf("explicit contextual translation %q", got)
	}
	if got := translator.X("missing context", "Built-in"); got != "Built-in" {
		t.Errorf("explicit contextual fallback %q", got)
	}
	if got := NewTranslator("en").N(1, "%d line", "%d lines", 1); got != "1 line" {
		t.Errorf("explicit English singular %q", got)
	}
	if got := NewTranslator("en").N(2, "%d line", "%d lines", 2); got != "2 lines" {
		t.Errorf("explicit English plural %q", got)
	}
	if got := translator.X("alternative", "Use %s", "Fast"); got != "先用 Fast" {
		t.Errorf("explicit context translation %q", got)
	}
	if got := NewTranslator("en").X("alternative", "Use %s", "Fast"); got != "Use Fast" {
		t.Errorf("explicit context fallback %q", got)
	}
	if got := Locale(); got != "en" {
		t.Errorf("translator changed global locale to %q", got)
	}
	SetLocale("zh-Hans")
	if got := CurrentTranslator().T("Settings"); got != "设置" {
		t.Errorf("current translator %q", got)
	}
}

func TestMatch(t *testing.T) {
	for in, want := range map[string]string{
		"": "en", "en": "en", "en-GB": "en", "fr-FR": "en",
		"zh": "zh-Hans", "zh-CN": "zh-Hans", "zh-Hans": "zh-Hans", "zh_Hans_CN": "zh-Hans", "zh-TW": "en", "ZH-HANS": "zh-Hans",
	} {
		if got := Match(in); got != want {
			t.Errorf("Match(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestCatalogsParse(t *testing.T) {
	defer SetLocale("en")
	for _, tag := range Supported() {
		if got := SetLocale(tag); got != tag {
			t.Errorf("SetLocale(%s) = %s", tag, got)
		}
	}
}

// TestNoDuplicateKeys fails on a key written twice in one catalog object:
// encoding/json keeps the last copy, so an edit to the first does nothing.
func TestNoDuplicateKeys(t *testing.T) {
	err := fs.WalkDir(localeFS, "locales", func(path string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() || !strings.HasSuffix(path, ".json") {
			return err
		}
		data, err := fs.ReadFile(localeFS, path)
		if err != nil {
			return err
		}
		dec := json.NewDecoder(bytes.NewReader(data))
		if err := checkDuplicateKeys(dec, func(key string) { t.Errorf("%s: duplicate key %q", path, key) }); err != nil {
			t.Errorf("%s: %v", path, err)
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
}

// checkDuplicateKeys reads one JSON value from dec and calls dup for each
// key that repeats within the same object.
func checkDuplicateKeys(dec *json.Decoder, dup func(string)) error {
	tok, err := dec.Token()
	if err != nil {
		return err
	}
	switch tok {
	case json.Delim('{'):
		seen := map[string]bool{}
		for dec.More() {
			key, err := dec.Token()
			if err != nil {
				return err
			}
			if seen[key.(string)] {
				dup(key.(string))
			}
			seen[key.(string)] = true
			if err := checkDuplicateKeys(dec, dup); err != nil {
				return err
			}
		}
		_, err = dec.Token()
	case json.Delim('['):
		for dec.More() {
			if err := checkDuplicateKeys(dec, dup); err != nil {
				return err
			}
		}
		_, err = dec.Token()
	}
	return err
}

func TestNames(t *testing.T) {
	for tag, want := range map[string]string{
		"en":      "English",
		"zh-Hans": "简体中文",
		"zh-Hant": "繁體中文",
		"ja":      "日本語",
		"ko":      "한국어",
		"es":      "Español",
		"fr":      "Français",
		"hi":      "हिन्दी",
		"ru":      "Русский",
		"xx":      "xx",
	} {
		if got := Name(tag); got != want {
			t.Errorf("Name(%q) = %q, want %q", tag, got, want)
		}
	}
}

func TestLocaleAgnosticDiscoveryAndMatching(t *testing.T) {
	multi := []string{"en", "zh-Hans", "zh-Hant", "ja", "ko", "es", "fr", "hi", "ru"}
	for in, want := range map[string]string{
		"":           "en",
		"en-GB":      "en",
		"zh":         "zh-Hans",
		"zh-CN":      "zh-Hans",
		"zh-SG":      "zh-Hans",
		"zh-TW":      "zh-Hant",
		"zh_Hant_HK": "zh-Hant",
		"zh-MO":      "zh-Hant",
		"ja-JP":      "ja",
		"ko_KR":      "ko",
		"es-419":     "es",
		"fr-CA":      "fr",
		"hi-IN":      "hi",
		"ru-RU":      "ru",
		"de-DE":      "en",
	} {
		if got := matchTag(in, multi); got != want {
			t.Errorf("matchTag(%q) = %q, want %q", in, got, want)
		}
	}

	if got := matchPreferred([]string{"de-DE", "ja-JP", "en-US"}, multi); got != "ja" {
		t.Errorf("matchPreferred(de, ja, en) = %q, want ja", got)
	}
	if got := matchPreferred([]string{"de-DE", "it-IT"}, multi); got != "en" {
		t.Errorf("matchPreferred(de, it) = %q, want en", got)
	}

	fake := fstest.MapFS{
		"locales/en.json":      {Data: []byte(`{}`)},
		"locales/ja/app.json":  {Data: []byte(`{}`)},
		"locales/zh-Hans.json": {Data: []byte(`{}`)},
		"locales/ru/core.json": {Data: []byte(`{}`)},
	}
	got := discoverLocales(fake)
	if len(got) != 4 || got[0] != "en" {
		t.Fatalf("discoverLocales = %v, want 4 locales starting with en", got)
	}
	for _, want := range []string{"en", "ja", "ru", "zh-Hans"} {
		found := false
		for _, g := range got {
			if g == want {
				found = true
				break
			}
		}
		if !found {
			t.Errorf("discoverLocales missing %q (got %v)", want, got)
		}
	}
}

func TestPluralRules(t *testing.T) {
	if !useSingular("en", 1) || useSingular("en", 0) || useSingular("en", 2) {
		t.Error("en plural rule mismatch")
	}
	for _, tag := range []string{"zh-Hans", "zh-Hant", "ja", "ko"} {
		if useSingular(tag, 0) || useSingular(tag, 1) || useSingular(tag, 2) {
			t.Errorf("%s should not use singular form", tag)
		}
	}
	for _, tag := range []string{"fr", "hi"} {
		if !useSingular(tag, 0) || !useSingular(tag, 1) || useSingular(tag, 2) {
			t.Errorf("%s should treat 0 and 1 as singular", tag)
		}
	}
	if !useSingular("es", 1) || useSingular("es", 0) || useSingular("es", 2) {
		t.Error("es plural rule mismatch")
	}
	if !useSingular("ru", 1) || !useSingular("ru", 21) || useSingular("ru", 11) || useSingular("ru", 2) || useSingular("ru", 0) {
		t.Error("ru plural rule mismatch")
	}
}

func TestLocaleAwareCalendarFormatting(t *testing.T) {
	day := time.Date(2024, 11, 22, 9, 5, 0, 0, time.UTC)
	if got := NewTranslator("zh-Hans").Date(day); got != "2024年11月22日" {
		t.Errorf("zh-Hans Date = %q", got)
	}
	if got := NewTranslator("en").Date(day); got != "Nov 22, 2024" {
		t.Errorf("en Date = %q", got)
	}
	if got := NewTranslator("zh-Hans").ShortMonth(time.November); got != "11月" {
		t.Errorf("zh-Hans ShortMonth = %q", got)
	}
	if got := NewTranslator("en").ShortMonth(time.November); got != "Nov" {
		t.Errorf("en ShortMonth = %q", got)
	}
	if got := NewTranslator("zh-Hans").WeekdayInitials(); got != [7]string{"日", "一", "二", "三", "四", "五", "六"} {
		t.Errorf("zh-Hans WeekdayInitials = %v", got)
	}
	if got := NewTranslator("en").WeekdayInitials(); got != [7]string{"S", "M", "T", "W", "T", "F", "S"} {
		t.Errorf("en WeekdayInitials = %v", got)
	}
	if got := formatDateForLocale("ja", day); got != "2024年11月22日" {
		t.Errorf("ja Date = %q", got)
	}
	if got := formatDateForLocale("ko", day); got != "2024년 11월 22일" {
		t.Errorf("ko Date = %q", got)
	}
	if got := shortMonthForLocale("ko", time.November); got != "11월" {
		t.Errorf("ko ShortMonth = %q", got)
	}
	if got := weekdayInitialsForLocale("ja"); got != [7]string{"日", "月", "火", "水", "木", "金", "土"} {
		t.Errorf("ja WeekdayInitials = %v", got)
	}
	if got := weekdayInitialsForLocale("ko"); got != [7]string{"일", "월", "화", "수", "목", "금", "토"} {
		t.Errorf("ko WeekdayInitials = %v", got)
	}
}

func TestDates(t *testing.T) {
	defer SetLocale("en")
	now := time.Now()
	this := time.Date(now.Year(), 3, 4, 15, 6, 0, 0, time.Local)
	old := time.Date(2024, 11, 22, 9, 5, 0, 0, time.Local)
	SetLocale("en")
	if got := DateTime(this); got != "Mar 4 15:06" {
		t.Errorf("en this year: %q", got)
	}
	if got := DateTime(old); got != "Nov 22, 2024 09:05" {
		t.Errorf("en: %q", got)
	}
	SetLocale("zh-Hans")
	if got := DateTime(this); got != "3月4日 15:06" {
		t.Errorf("zh this year: %q", got)
	}
	if got, want := DateTime(old), "2024年11月22日 09:05"; got != want {
		t.Errorf("zh: %q", got)
	}
	if got := Date(old); got != "2024年11月22日" {
		t.Errorf("zh date: %q", got)
	}
	zone := time.FixedZone("UTC+8", 8*60*60)
	now = time.Date(2026, 1, 2, 15, 4, 0, 0, zone)
	value := now.Add(-48 * time.Hour)
	if got := NewTranslator("en").DateTimeAt(value, now); got != "Dec 31, 2025 15:04" {
		t.Errorf("explicit zone: %q", got)
	}
	if got := NewTranslator("zh-Hans").DateTimeAt(value, now); got != "2025年12月31日 15:04" {
		t.Errorf("explicit zone and locale: %q", got)
	}
}

// TestReadMessages: a locale's catalog is locales/<tag>.json when it
// exists plus every locales/<tag>/*.json merged in name order; a key in
// two files or broken JSON is an error, and an unknown tag is empty.
func TestReadMessages(t *testing.T) {
	fsys := fstest.MapFS{
		"locales/en.json":         &fstest.MapFile{Data: []byte(`{}`)},
		"locales/zh/a.json":       &fstest.MapFile{Data: []byte(`{"One": "一", "Two": "二"}`)},
		"locales/zh/b.json":       &fstest.MapFile{Data: []byte(`{"Three": "三"}`)},
		"locales/dup.json":        &fstest.MapFile{Data: []byte(`{"One": "一"}`)},
		"locales/dup/extra.json":  &fstest.MapFile{Data: []byte(`{"One": "一"}`)},
		"locales/bad/broken.json": &fstest.MapFile{Data: []byte(`{"One":`)},
		"locales/bad/notes.txt":   &fstest.MapFile{Data: []byte(`not a catalog`)},
		"locales/bad/sub/c.json":  &fstest.MapFile{Data: []byte(`{"Hidden": "x"}`)},
	}
	m, err := readMessages(fsys, "zh")
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]string{"One": "一", "Two": "二", "Three": "三"}
	if !maps.Equal(m, want) {
		t.Errorf("split merge: %v", m)
	}
	if m, err := readMessages(fsys, "en"); err != nil || len(m) != 0 {
		t.Errorf("en: %v, %v", m, err)
	}
	if m, err := readMessages(fsys, "de"); err != nil || len(m) != 0 {
		t.Errorf("unknown tag: %v, %v", m, err)
	}
	if _, err := readMessages(fsys, "dup"); err == nil {
		t.Error("a key in two files is an error")
	}
	if _, err := readMessages(fsys, "bad"); err == nil {
		t.Error("broken JSON is an error")
	}
}
