package models

import (
	"regexp"
	"testing"
)

func TestSpeakerCheckpoints(t *testing.T) {
	mac, win := SpeakerModelOn("darwin"), SpeakerModelOn("windows")
	if mac.ID != win.ID || win.ID != SpeakerDiarization || mac.Family != win.Family ||
		mac.Runtime != CoreML || win.Runtime != ONNX || win.Repo == mac.Repo ||
		mac.Size() != 199064771 || win.Size() != 105855561 {
		t.Fatalf("bad speaker projection: %s (%d) / %s (%d)", mac.Runtime, mac.Size(), win.Runtime, win.Size())
	}
	sha := regexp.MustCompile("^[a-f0-9]{64}$")
	for _, item := range []Model{mac, win} {
		for _, file := range item.Files {
			if !sha.MatchString(file.SHA256) || file.Size <= 0 {
				t.Fatalf("%s: unverified file %s", item.Repo, file.Path)
			}
		}
	}
}
