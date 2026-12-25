//go:build darwin

package macx

import "testing"

// TestTextFrameLoads: what TextFrame calls is there, and an app that is
// not has no text.
func TestTextFrameLoads(t *testing.T) {
	if err := loadAXText(); err != nil {
		t.Fatal(err)
	}
	if frame, ok := TextFrame(1<<30, 0, "text"); ok {
		t.Errorf("no app has text at %+v", frame)
	}
	if frame, ok := TextFrame(1, -1, "text"); ok {
		t.Errorf("text without a place is at %+v", frame)
	}
	CommandDown()
}
