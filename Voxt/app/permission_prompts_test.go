package main

import (
	"encoding/json"
	"os"
	"regexp"
	"strings"
	"testing"
)

// TestPermissionPromptsOneLanguage: macOS asks for each permission with the
// app's usage description in the app's language. Info.plist (mygo.json)
// holds the English texts alone, and zh-Hans.lproj/InfoPlist.strings the
// Chinese ones for the same keys; a text of both languages in Info.plist
// showed English and Chinese in one prompt.
func TestPermissionPromptsOneLanguage(t *testing.T) {
	data, err := os.ReadFile("mygo.json")
	if err != nil {
		t.Fatal(err)
	}
	var config struct {
		MacOS struct {
			InfoPlist map[string]any `json:"infoPlist"`
		} `json:"macos"`
	}
	if err := json.Unmarshal(data, &config); err != nil {
		t.Fatal(err)
	}
	plist := config.MacOS.InfoPlist
	if plist["CFBundleDevelopmentRegion"] != "en" {
		t.Errorf("mygo.json: CFBundleDevelopmentRegion is %v, not en", plist["CFBundleDevelopmentRegion"])
	}
	english := map[string]string{}
	for key, value := range plist {
		if strings.HasSuffix(key, "UsageDescription") {
			english[key], _ = value.(string)
		}
	}
	if len(english) == 0 {
		t.Fatal("mygo.json: no usage descriptions")
	}
	for key, text := range english {
		if hasHan(text) {
			t.Errorf("mygo.json: %s has Chinese in the English prompt: %q", key, text)
		}
	}
	helper, err := os.ReadFile("helper/Support/Info.plist")
	if err != nil {
		t.Fatal(err)
	}
	if hasHan(string(helper)) {
		t.Error("helper/Support/Info.plist: Chinese in the helper's English prompts")
	}

	chinese := readStrings(t, "resources/darwin/zh-Hans.lproj/InfoPlist.strings")
	for key := range english {
		if !hasHan(chinese[key]) {
			t.Errorf("zh-Hans.lproj/InfoPlist.strings: no Chinese text for %s", key)
		}
	}
	for key := range chinese {
		if _, ok := english[key]; !ok {
			t.Errorf("zh-Hans.lproj/InfoPlist.strings: %s is not in mygo.json", key)
		}
	}
	if own := readStrings(t, "resources/darwin/en.lproj/InfoPlist.strings"); len(own) > 0 {
		t.Errorf("en.lproj/InfoPlist.strings: %d texts beside mygo.json's English ones", len(own))
	}
}

// stringsEntry is a line `"key" = "value";` of a .strings file.
var stringsEntry = regexp.MustCompile(`(?m)^"([^"]+)"\s*=\s*"((?:[^"\\]|\\.)*)";`)

// readStrings returns the keys and values of a .strings file, as written in
// the text format.
func readStrings(t *testing.T, path string) map[string]string {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	out := map[string]string{}
	for _, m := range stringsEntry.FindAllStringSubmatch(string(data), -1) {
		out[m[1]] = m[2]
	}
	return out
}
