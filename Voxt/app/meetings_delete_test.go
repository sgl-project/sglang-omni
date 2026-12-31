package main

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// undeletableMeetings is a library whose meetings cannot be deleted.
type undeletableMeetings struct{ libraryStore }

type undeletableMeetingsRepo struct{ store.Meetings }

func (s undeletableMeetings) Meetings() store.Meetings {
	return undeletableMeetingsRepo{s.libraryStore.Meetings()}
}

func (undeletableMeetingsRepo) DeleteMeeting(context.Context, string) error {
	return errors.New("database is locked")
}

// TestDeleteMeetingRecording: a meeting's recording goes with it, also when
// the page's list does not hold the meeting, and stays when the meeting
// could not be deleted.
func TestDeleteMeetingRecording(t *testing.T) {
	for _, tc := range []struct {
		name        string
		undeletable bool
	}{{"not in the list", false}, {"the delete fails", true}} {
		t.Run(tc.name, func(t *testing.T) {
			a, _, tt := newTestApp(t)
			ctx := context.Background()
			if _, err := a.lib.store.Meetings().CreateMeeting(ctx, store.Meeting{ID: "m1", Status: store.MeetingDone, Mode: store.MeetingModeMeeting, Audio: "m1"}); err != nil {
				t.Fatal(err)
			}
			folder := filepath.Join(a.dataDir(), "meetings", "m1")
			if err := os.MkdirAll(folder, 0o755); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(folder, "mic.wav"), []byte("RIFF"), 0o644); err != nil {
				t.Fatal(err)
			}
			a.navigate("/meetings")
			frames(tt)
			if tc.undeletable {
				a.lib.store = undeletableMeetings{a.lib.store}
			} else {
				a.searchMeetings("nothing matches this")
			}
			a.deleteMeeting("m1")
			frames(tt)
			_, _, rowErr := a.lib.store.Meetings().Meeting(ctx, "m1")
			_, audioErr := os.Stat(filepath.Join(folder, "mic.wav"))
			if kept := rowErr == nil; kept != tc.undeletable {
				t.Errorf("the meeting is kept: %v", kept)
			}
			if kept := audioErr == nil; kept != tc.undeletable {
				t.Errorf("the recording is kept: %v", kept)
			}
			if said := hasPrefix(tt, "Could not delete the meeting"); said != tc.undeletable {
				t.Errorf("says it failed: %v, %q", said, firstTexts(tt))
			}
		})
	}
}
