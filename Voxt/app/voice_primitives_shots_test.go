package main

import (
	"image"
	"image/png"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
)

// TestVoicePrimitivesShots renders the fixture demo's page of the voice
// surfaces' building blocks (voice_primitives_demo.go) a moment into its
// loop: the whole page, and each column (light, dark, less motion):
//
//	VOXTNEW_VOICE_SHOTS=/tmp/voice go test -run TestVoicePrimitivesShots ./app
func TestVoicePrimitivesShots(t *testing.T) {
	out := os.Getenv("VOXTNEW_VOICE_SHOTS")
	if out == "" {
		t.Skip("set VOXTNEW_VOICE_SHOTS to a directory")
	}
	if err := os.MkdirAll(out, 0o755); err != nil {
		t.Fatal(err)
	}
	host := voicePrimitivesHost(t)
	tt := ui.NewTester(func(c *ui.Context) { voicePrimitivesDemo(c, *host.current().state.VoicePrimitives, &host.voiceDemoUI) }, 1100, 1000)
	tt.SetFontSmoothing(hudSmoothing)
	tt.SetScale(2)
	tt.Frame()
	for _, at := range []struct {
		name string
		d    time.Duration
	}{{"t0.1s", 100 * time.Millisecond}, {"t0.3s", 200 * time.Millisecond}, {"t1.5s", 1200 * time.Millisecond}} {
		tt.Advance(at.d)
		tt.Frame()
		img := tt.Image()
		save(t, filepath.Join(out, "primitives-page-"+at.name+".png"), img)
		if at.name != "t1.5s" {
			continue
		}
		// The columns: 24 in, 312 wide, 16 apart, at scale 2.
		for i, name := range []string{"light", "dark", "reduced-motion"} {
			x := (24 + i*(312+16)) * 2
			save(t, filepath.Join(out, "primitives-"+name+".png"), img.SubImage(image.Rect(x, 0, x+312*2+2, 1000*2)))
		}
	}
}

// voicePrimitivesHost is the fixture demo on its building blocks' page.
func voicePrimitivesHost(t *testing.T) *meetingDemoHost {
	t.Helper()
	host, err := loadMeetingDemoHost("testdata/meeting")
	if err != nil {
		t.Fatal(err)
	}
	for i, f := range host.fixtures {
		if f.name == "en/voice-primitives" {
			host.selectMeetingFixture(i - host.selected)
			return host
		}
	}
	t.Fatal("no en/voice-primitives fixture")
	return nil
}

func save(t *testing.T, path string, img image.Image) {
	t.Helper()
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if err := png.Encode(f, img); err != nil {
		t.Fatal(err)
	}
}

// voicePrimitivesSentinel is the text the building blocks' demo page
// shows (meetingDemoSentinel).
func voicePrimitivesSentinel(state meetingFixtureState) string {
	if state.Kind != "voice-primitives" {
		return ""
	}
	return state.VoicePrimitives.Title
}
