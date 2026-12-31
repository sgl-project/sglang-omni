package main

// Only platform-specific fields differ from the common UI fixtures. A
// rule names the scenarios and the *old* macOS value as well as the new
// one. A changed Mac field must be reviewed before the rule applies.
// Neither expected value is computed by the app code under test.

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"strconv"
	"strings"
	"testing"
)

type windowsField struct {
	Path, Cases  string
	Mac, Windows any
}

type windowsExpectations map[string][]windowsField

func readWindowsExpectations(t *testing.T, locale string) windowsExpectations {
	t.Helper()
	data, err := os.ReadFile(filepath.Join("testdata", "platform", "windows-"+locale+".json"))
	if err != nil {
		t.Fatal(err)
	}
	var fields []windowsField
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.DisallowUnknownFields()
	decoder.UseNumber()
	if err := decoder.Decode(&fields); err != nil {
		t.Fatal(err)
	}
	rules := windowsExpectations{}
	for _, field := range fields {
		if field.Path == "" || field.Cases == "" || reflect.DeepEqual(field.Mac, field.Windows) {
			t.Fatalf("empty Windows rule in %s: %+v", locale, field)
		}
		for _, name := range strings.Fields(field.Cases) {
			if !filepath.IsLocal(name) || filepath.Base(name) != name {
				t.Fatal(name)
			}
			rules[name] = append(rules[name], field)
		}
	}
	return rules
}

func platformObject(t *testing.T, data []byte) any {
	t.Helper()
	var object any
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.UseNumber()
	if err := decoder.Decode(&object); err != nil {
		t.Fatal(err)
	}
	return object
}

func (rules windowsExpectations) apply(t *testing.T, name string, data []byte) []byte {
	t.Helper()
	if len(rules[name]) == 0 {
		return data
	}
	missing := map[string]any{"$missing": true}
	obj := platformObject(t, data)
	seen := map[string]bool{}
	for _, field := range rules[name] {
		if seen[field.Path] {
			t.Fatalf("%s: repeated Windows field %s", name, field.Path)
		}
		seen[field.Path] = true
		parent := obj
		path := strings.Split(field.Path, ".")
		for _, part := range path[:len(path)-1] {
			switch v := parent.(type) {
			case map[string]any:
				parent = v[part]
			case []any:
				i, err := strconv.Atoi(part)
				if err != nil || i < 0 || i >= len(v) {
					t.Fatalf("%s: invalid index in %s", name, field.Path)
				}
				parent = v[i]
			default:
				t.Fatalf("%s: missing path %s", name, field.Path)
			}
		}
		values, ok := parent.(map[string]any)
		if !ok {
			t.Fatalf("%s: invalid parent in %s", name, field.Path)
		}
		key := path[len(path)-1]
		got, exists := values[key]
		if !exists {
			got = missing
		}
		if !reflect.DeepEqual(got, field.Mac) {
			t.Fatalf("review Windows mapping after Mac change at %s/%s: %v, expected %v", name, field.Path, got, field.Mac)
		}
		if reflect.DeepEqual(field.Windows, missing) {
			delete(values, key)
		} else {
			values[key] = field.Windows
		}
	}
	raw, err := json.MarshalIndent(obj, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	return append(raw, '\n')
}

// Validate all mapped fields on both architectures, including a Mac build
// where they aren't needed for the native golden comparison.
func TestWindowsFixtureInputs(t *testing.T) {
	for _, locale := range []string{"en", "zh-Hans"} {
		rules := readWindowsExpectations(t, locale)
		for name := range rules {
			data, err := os.ReadFile(filepath.Join("testdata", "meeting", locale, name+".json"))
			if err != nil {
				t.Fatal(err)
			}
			var fixture meetingFixtureState
			decoder := json.NewDecoder(bytes.NewReader(rules.apply(t, name, data)))
			decoder.DisallowUnknownFields()
			if err := decoder.Decode(&fixture); err != nil || fixture.Name != name {
				t.Fatalf("%s/%s: invalid fixture: %v", locale, name, err)
			}
		}
	}
}

func windowsShortcutFixture(t *testing.T, locale, name string) meetingFixtureState {
	t.Helper()
	data, err := os.ReadFile(filepath.Join("testdata", "meeting", locale, name+".json"))
	if err != nil {
		t.Fatal(err)
	}
	raw := readWindowsExpectations(t, locale).apply(t, name, data)
	var fixture meetingFixtureState
	if err := json.Unmarshal(fixturePlatformText(raw), &fixture); err != nil {
		t.Fatal(err)
	}
	return fixture
}
