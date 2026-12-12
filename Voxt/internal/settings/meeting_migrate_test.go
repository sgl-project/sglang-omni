package settings

import (
	"encoding/json"
	"testing"
)

// TestSpeakerLabelsKeptForExistingInstalls: a meeting's speaker labels
// are off for a new install; a document from before version 8, when MTD
// labelled speakers once installed, keeps them on; one saved off stays off.
func TestSpeakerLabelsKeptForExistingInstalls(t *testing.T) {
	if s, err := Migrate(nil); err != nil || s.Features.Meeting.Speakers {
		t.Fatalf("fresh install: speakers %t %v", s.Features.Meeting.Speakers, err)
	}
	if s, err := Migrate([]byte(`{"version":7}`)); err != nil || !s.Features.Meeting.Speakers {
		t.Fatalf("version 7: speakers %t %v", s.Features.Meeting.Speakers, err)
	}
	data, _ := json.Marshal(Defaults())
	if s, err := Migrate(data); err != nil || s.Features.Meeting.Speakers {
		t.Fatalf("saved off: speakers %t %v", s.Features.Meeting.Speakers, err)
	}
}
