//go:build !windows

package harness

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

func TestDocumentPermissionNeedsVerifiedCall(t *testing.T) {
	home, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(home, "notes.txt")
	input := `{"file_path":"` + path + `","sandbox_permissions":"danger-full-access","content":"notes"}`
	for _, tc := range []struct {
		origin, request string
		ok              bool
	}{
		{"main", `{"sessionId":"main","toolName":"write","callId":"c"}`, true},
		{"helper", `{"sessionId":"helper","toolName":"write","callId":"c"}`, false},
		{"main", `{"toolName":"write","callId":"c"}`, false},
		{"main", `{"sessionId":"main","callId":"c"}`, false},
	} {
		s := New(Config{ID: "main", Approve: true})
		s.snap.State = Working
		s.snap.Steps = []Step{{ID: "c", sessionID: tc.origin, Tool: "write", Input: input}}
		s.askPermission(&process{}, incoming{ID: json.RawMessage("1"), Params: json.RawMessage(tc.request)})
		if len(s.snap.Asks) != 1 {
			t.Fatal("missing request")
		}
		file, create := s.snap.Asks[0].Document(home)
		if create != tc.ok || (file.Path == path) != tc.ok {
			t.Fatalf("%s: %+v", tc.request, file)
		}
	}
}

func TestDocumentPermissionBoundaries(t *testing.T) {
	home, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	outside := t.TempDir()
	if err := os.Symlink(outside, filepath.Join(home, "link")); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(filepath.Join(outside, "missing"), filepath.Join(home, "leaf.txt")); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"link/notes.md", "leaf.txt", "Library/report.txt", ".ssh/key.txt", "foo.app/notes.md", "../notes.txt", "a/../notes.txt", "script.sh", "package.json", "notes.txt", "notes.md"} {
		path := home + "/" + name
		extra := ""
		switch name {
		case "notes.txt":
			extra = `,"file_path":"` + home + `/second.txt"`
		case "notes.md":
			extra = `,"path":"` + home + `/second.md"`
		}
		ask := Ask{Matched: true, Step: Step{Tool: "write", Input: `{"file_path":"` + path + `","sandbox_permissions":"danger-full-access","content":"text"` + extra + `}`}}
		if f, _ := ask.Document(home); f.Path != "" {
			t.Errorf("accepted %s", name)
		}
	}
}
