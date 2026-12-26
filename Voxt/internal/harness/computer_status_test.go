package harness

import (
	"path/filepath"
	"strings"
	"testing"
)

func TestNativeComputerStatus(t *testing.T) {
	gen := strings.Repeat("a", 64)
	for _, name := range []string{gen, "", strings.Repeat("../", 21) + "a", "unknown"} {
		path, err := computerBundlePath("/signed", []byte(`{"bundle":"`+name+`"}`))
		if (err == nil) != (name == gen) || err == nil && path != filepath.Join("/signed", gen, computerBundle) {
			t.Fatal(name, path, err)
		}
	}
	data := `{"id":"voxt","result":{"accessibility":true,"screenRecording":false,"launchApplication":{"path":"/test/DSH Computer Use.app"}}}`
	got, err := computerStatus([]byte(data))
	if err != nil || !got.Accessibility || got.ScreenRecording || got.Path != "/test/DSH Computer Use.app" {
		t.Fatal(got, err)
	}
	for _, raw := range []string{strings.Replace(data, "voxt", "other", 1), strings.Replace(data, "false", "null", 1), `{"id":"voxt","error":{}}`} {
		if _, err := computerStatus([]byte(raw)); err == nil {
			t.Fatal(raw)
		}
	}
}
