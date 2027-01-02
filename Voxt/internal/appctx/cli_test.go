package appctx

import (
	"reflect"
	"strings"
	"testing"
)

func TestParseStrictAndFormat(t *testing.T) {
	raw := []byte(`{
  "groups": [
    {
      "id": "g-chat",
      "name": "  WeChat & Slack -> Chat  ",
      "enabled": true,
      "prompt": "Keep it <short> & casual -> no greetings.",
      "apps": [
        {"bundleId": " com.tencent.xinWeChat ", "name": " WeChat "},
        {"bundleId": "COM.TENCENT.XINWECHAT", "name": "Duplicate"}
      ],
      "urls": [" app.slack.com ", "https://app.slack.com/"],
      "autoKey": "command+return",
      "features": {"transcribe": true, "translate": false, "rewrite": true},
      "transcribeCleanup": "off"
    }
  ]
}`)
	got, err := ParseStrict(raw)
	if err != nil {
		t.Fatalf("ParseStrict: %v", err)
	}
	want := Rules{
		Version: Version,
		Groups: []Group{{
			ID:                "g-chat",
			Name:              "WeChat & Slack -> Chat",
			Enabled:           true,
			Prompt:            "Keep it <short> & casual -> no greetings.",
			Apps:              []App{{BundleID: "com.tencent.xinWeChat", Name: "WeChat"}},
			URLs:              []string{"app.slack.com"},
			AutoKey:           "Command+Return",
			Features:          Features{Transcribe: true, Translate: false, Rewrite: true},
			TranscribeCleanup: CleanupOff,
		}},
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %+v\nwant %+v", got, want)
	}

	formatted, err := Format(got)
	if err != nil {
		t.Fatalf("Format: %v", err)
	}
	if !strings.HasSuffix(string(formatted), "\n") {
		t.Errorf("Format output lacks trailing newline: %q", formatted)
	}
	if strings.Contains(string(formatted), `\u003c`) || strings.Contains(string(formatted), `\u003e`) || strings.Contains(string(formatted), `\u0026`) {
		t.Errorf("Format escaped HTML characters:\n%s", formatted)
	}
	roundTrip, err := ParseStrict(formatted)
	if err != nil {
		t.Fatalf("ParseStrict(Format): %v", err)
	}
	if !reflect.DeepEqual(roundTrip, want) {
		t.Fatalf("round-trip mismatch:\ngot  %+v\nwant %+v", roundTrip, want)
	}

	empty, err := ParseStrict([]byte(`{"version":1,"groups":[]}`))
	if err != nil || empty.Version != Version || len(empty.Groups) != 0 {
		t.Fatalf("empty groups: %+v %v", empty, err)
	}
	emptyOut, err := Format(Rules{})
	if err != nil {
		t.Fatalf("Format(empty): %v", err)
	}
	if !strings.Contains(string(emptyOut), `"groups": []`) {
		t.Errorf("Format(empty) = %s, want empty JSON array", emptyOut)
	}
}

func TestLegacyParseFormatRoundTripsThroughParseStrict(t *testing.T) {
	cases := []struct {
		name string
		raw  []byte
	}{
		{
			name: "missing version enabled features and legacy fields",
			raw: []byte(`{
				"legacyRoot": true,
				"groups": [
					{"id": "g-legacy", "name": "  Legacy  ", "prompt": "Old prompt", "apps": [{"bundleId": " com.example.app "}, {"bundleId": "COM.EXAMPLE.APP"}], "urls": ["github.com", "https://github.com/"], "legacyFlag": 1},
					{"id": "", "name": "Dropped without id"}
				]
			}`),
		},
		{
			name: "empty legacy document",
			raw:  []byte(""),
		},
		{
			name: "empty object legacy document",
			raw:  []byte(`{}`),
		},
		{
			name: "disabled group with empty features",
			raw:  []byte(`{"version":1,"groups":[{"id":"g-off","name":"Off","enabled":false,"features":{}}]}`),
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			parsed, err := Parse(tc.raw)
			if err != nil {
				t.Fatalf("Parse: %v", err)
			}
			formatted, err := Format(parsed)
			if err != nil {
				t.Fatalf("Format: %v", err)
			}
			strict, err := ParseStrict(formatted)
			if err != nil {
				t.Fatalf("ParseStrict(Format(Parse(...))): %v\nJSON:\n%s", err, formatted)
			}
			if !reflect.DeepEqual(strict, parsed) {
				t.Fatalf("round-trip mismatch:\ngot  %+v\nwant %+v", strict, parsed)
			}
		})
	}
}

func TestParseStrictFailures(t *testing.T) {
	cases := []struct {
		name string
		data []byte
		want string
	}{
		{"invalid utf-8", []byte("{\xfe}"), "UTF-8"},
		{"empty", nil, "empty"},
		{"whitespace only", []byte("  \n\t "), "empty"},
		{"malformed json", []byte("{"), "appctx:"},
		{"trailing garbage", []byte(`{"version":1,"groups":[]} trailing`), "trailing"},
		{"null root", []byte(`null`), "groups"},
		{"array root", []byte(`[]`), "appctx:"},
		{"missing groups", []byte(`{"version":1}`), "groups"},
		{"null groups", []byte(`{"version":1,"groups":null}`), "groups"},
		{"unknown root field", []byte(`{"version":1,"groups":[],"extra":true}`), "unknown field"},
		{"unknown group field", []byte(`{"version":1,"groups":[{"id":"g-1","auto_key":"Return"}]}`), "unknown field"},
		{"unknown app field", []byte(`{"version":1,"groups":[{"id":"g-1","apps":[{"bundle_id":"com.x"}]}]}`), "unknown field"},
		{"unsupported version", []byte(`{"version":2,"groups":[]}`), "version"},
		{"null version", []byte(`{"version":null,"groups":[]}`), "version"},
		{"string version", []byte(`{"version":"1","groups":[]}`), "version"},
		{"missing group id", []byte(`{"version":1,"groups":[{"name":"No ID","enabled":true,"features":{}}]}`), "id"},
		{"null group element", []byte(`{"version":1,"groups":[null]}`), "id"},
		{"whitespace group id", []byte(`{"version":1,"groups":[{"id":" g-1 ","enabled":true,"features":{}}]}`), "id"},
		{"slash group id", []byte(`{"version":1,"groups":[{"id":"work/slack","enabled":true,"features":{}}]}`), "id"},
		{"backslash group id", []byte(`{"version":1,"groups":[{"id":"work\\slack","enabled":true,"features":{}}]}`), "id"},
		{"dot group id", []byte(`{"version":1,"groups":[{"id":".","enabled":true,"features":{}}]}`), "id"},
		{"dotdot group id", []byte(`{"version":1,"groups":[{"id":"..","enabled":true,"features":{}}]}`), "id"},
		{"newline group id", []byte(`{"version":1,"groups":[{"id":"g-1\nline","enabled":true,"features":{}}]}`), "id"},
		{"nul group id", []byte(`{"version":1,"groups":[{"id":"g-1\u0000nul","enabled":true,"features":{}}]}`), "id"},
		{"overlong group id", []byte(`{"version":1,"groups":[{"id":"` + strings.Repeat("a", 251) + `","enabled":true,"features":{}}]}`), "id"},
		{"duplicate group id", []byte(`{"version":1,"groups":[{"id":"g-1","enabled":true,"features":{}},{"id":"g-1","enabled":true,"features":{}}]}`), "duplicate"},
		{"missing enabled", []byte(`{"version":1,"groups":[{"id":"g-1","features":{"transcribe":true}}]}`), "enabled"},
		{"null enabled", []byte(`{"version":1,"groups":[{"id":"g-1","enabled":null,"features":{"transcribe":true}}]}`), "enabled"},
		{"missing features", []byte(`{"version":1,"groups":[{"id":"g-1","enabled":true}]}`), "features"},
		{"null features", []byte(`{"version":1,"groups":[{"id":"g-1","enabled":true,"features":null}]}`), "features"},
		{"null feature flag", []byte(`{"version":1,"groups":[{"id":"g-1","enabled":true,"features":{"transcribe":null,"translate":false,"rewrite":true}}]}`), "features.transcribe"},
		{"partial group patch", []byte(`{"version":1,"groups":[{"id":"g-chat","prompt":"new"}]}`), "enabled"},
		{"blank bundle id", []byte(`{"version":1,"groups":[{"id":"g-1","enabled":true,"features":{},"apps":[{"bundleId":" "}]}]}`), "bundleId"},
		{"bundle id with space", []byte(`{"version":1,"groups":[{"id":"g-1","enabled":true,"features":{},"apps":[{"bundleId":"com.bad app"}]}]}`), "bundleId"},
		{"bundle id with slash", []byte(`{"version":1,"groups":[{"id":"g-1","enabled":true,"features":{},"apps":[{"bundleId":"com.bad/app"}]}]}`), "bundleId"},
		{"invalid url pattern", []byte(`{"version":1,"groups":[{"id":"g-1","enabled":true,"features":{},"urls":["not a site"]}]}`), "website rule"},
		{"invalid auto key", []byte(`{"version":1,"groups":[{"id":"g-1","enabled":true,"features":{},"autoKey":"Mouse4"}]}`), "autoKey"},
		{"unknown auto key", []byte(`{"version":1,"groups":[{"id":"g-1","enabled":true,"features":{},"autoKey":"BogusKey"}]}`), "autoKey"},
		{"unknown transcribeCleanup", []byte(`{"version":1,"groups":[{"id":"g-1","enabled":true,"features":{},"transcribeCleanup":"true"}]}`), "transcribeCleanup"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := ParseStrict(tc.data); err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Errorf("ParseStrict(%q) = %v, want error containing %q", tc.data, err, tc.want)
			}
		})
	}
}

func TestMergeRules(t *testing.T) {
	base := Rules{
		Version: Version,
		Groups: []Group{
			{ID: "g-chat", Name: "Chat", Enabled: true, Prompt: "Old chat", Apps: []App{{BundleID: "com.tencent.xinWeChat", Name: "WeChat"}}, Features: DefaultFeatures},
			{ID: "g-code", Name: "Code", Enabled: true, Prompt: "Code", URLs: []string{"github.com"}, Features: DefaultFeatures},
		},
	}
	incoming := Rules{
		Version: Version,
		Groups: []Group{
			{ID: "g-chat", Name: "WeChat", Enabled: true, Prompt: "Updated chat", Apps: []App{{BundleID: "com.tencent.xinWeChat", Name: "WeChat"}}, AutoKey: "Return", Features: DefaultFeatures},
			{ID: "g-safari", Name: "Safari Slack", Enabled: true, Prompt: "Slack tone", URLs: []string{"app.slack.com"}, Features: DefaultFeatures},
		},
	}
	merged, added, updated := Merge(base, incoming)
	if added != 1 || updated != 1 {
		t.Fatalf("counts: added=%d updated=%d, want 1, 1", added, updated)
	}
	if len(merged.Groups) != 3 {
		t.Fatalf("len(groups) = %d, want 3", len(merged.Groups))
	}
	// Existing order is preserved: g-chat updated in place, g-code kept, g-safari appended.
	if merged.Groups[0].ID != "g-chat" || merged.Groups[0].Prompt != "Updated chat" || merged.Groups[0].AutoKey != "Return" {
		t.Errorf("group 0 = %+v", merged.Groups[0])
	}
	if merged.Groups[1].ID != "g-code" || merged.Groups[1].Prompt != "Code" {
		t.Errorf("group 1 = %+v", merged.Groups[1])
	}
	if merged.Groups[2].ID != "g-safari" || merged.Groups[2].Prompt != "Slack tone" {
		t.Errorf("group 2 = %+v", merged.Groups[2])
	}
	// Base is not mutated.
	if base.Groups[0].Prompt != "Old chat" {
		t.Errorf("base mutated: %+v", base.Groups[0])
	}
	// Empty incoming is a no-op.
	same, added, updated := Merge(base, Rules{Version: Version})
	if added != 0 || updated != 0 || !reflect.DeepEqual(same, base) {
		t.Errorf("empty merge: added=%d updated=%d same=%+v", added, updated, same)
	}
}
