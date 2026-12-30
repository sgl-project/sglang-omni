package harness

import (
	"strings"
	"testing"
)

func TestNativeComputerStatus(t *testing.T) {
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
