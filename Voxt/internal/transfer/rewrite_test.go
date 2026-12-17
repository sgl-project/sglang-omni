package transfer

import (
	"bytes"
	"encoding/json/v2"
	"os"
	"path/filepath"
	"testing"
)

func TestRewriteFileScopeAndVersions(t *testing.T) {
	file := filepath.Join(t.TempDir(), "one.voxtsettings")
	pass := []byte("synthetic-password")
	r := Rewrite{Prompt: "Short sentences.", settingsVersion: 4, databaseVersion: 7}
	if err := r.Export(file, pass); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(file)
	if err != nil {
		t.Fatal(err)
	}
	raw, err := unseal(data, pass)
	if err != nil {
		t.Fatal(err)
	}
	var doc document
	if err := json.Unmarshal(raw, &doc, json.RejectUnknownMembers(true)); err != nil || len(doc.Items) != 1 || doc.Items[0].ID != rewriteID || doc.DatabaseVersion != 7 || doc.SettingsVersion != 4 {
		t.Fatal("unexpected export scope or version", err)
	}
	if got, err := PreviewRewrite(file, pass); err != nil || got != r.Prompt {
		t.Fatal("round trip", err)
	}
	for _, pair := range [][2]string{
		{`"formatVersion":1`, `"formatVersion":99`},
		{`"settingsVersion":4`, `"settingsVersion":999`},
		{`"databaseVersion":7`, `"databaseVersion":999`},
		{rewriteID, "features.meeting.prompt"},
		{`"value":`, `"unknown":1,"value":`},
		{`"kind":"option"`, `"kind":"option","kind":"option"`},
	} {
		changed := bytes.Replace(raw, []byte(pair[0]), []byte(pair[1]), 1)
		if bytes.Equal(changed, raw) {
			t.Fatal("unchanged test case", pair[0])
		}
		bad, err := seal(changed, pass)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(file, bad, 0600); err != nil {
			t.Fatal(err)
		}
		if _, err := PreviewRewrite(file, pass); err == nil {
			t.Errorf("accepted %s", pair[1])
		}
	}
}
