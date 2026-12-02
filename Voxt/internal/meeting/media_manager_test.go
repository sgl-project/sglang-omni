package meeting_test

import (
	"context"
	"errors"
	"path/filepath"
	"sync"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
)

// capture.others runs only for a meeting held in a known native app, for
// that app, beside the tracks; a pause stops it and Resume starts it again.
func TestOthersOnlyForAKnownApp(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	s, err := sqlitestore.Open(ctx, filepath.Join(dir, "db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { s.Close() })
	var mu sync.Mutex
	var asked []string
	others := newFakeAudio(nil)
	m := meeting.NewManager(meeting.Config{
		Mic: newFakeAudio([]byte{1, 2}), System: newFakeAudio([]byte{1, 2}),
		Others: func(app string) session.Audio {
			mu.Lock()
			defer mu.Unlock()
			asked = append(asked, app)
			return others
		},
		Store: s.Meetings(), Dir: filepath.Join(dir, "meetings"), Now: time.Now,
		Privacy:   func() settings.Privacy { return settings.Privacy{KeepHistory: true} },
		FreeSpace: func(string) (int64, error) { return meeting.DiskMinStartBytes() + 1, nil },
	})
	// capture.others starts and stops without the caller waiting for it.
	waitRunning := func(want int) {
		t.Helper()
		tick := time.NewTicker(5 * time.Millisecond)
		defer tick.Stop()
		deadline := time.After(2 * time.Second)
		for others.running() != want {
			select {
			case <-deadline:
				t.Fatalf("capture.others running %d, want %d", others.running(), want)
			case <-tick.C:
			}
		}
	}
	id, err := m.Start(ctx, meeting.StartRequest{Mode: meeting.ModeMeeting})
	if err != nil {
		t.Fatal(err)
	}
	if err := m.Discard(ctx, id); err != nil {
		t.Fatal(err)
	}
	if len(asked) != 0 {
		t.Fatalf("a meeting without its app asked for %v", asked)
	}
	id, err = m.Start(ctx, meeting.StartRequest{Mode: meeting.ModeMeeting, App: "us.zoom.xos"})
	if err != nil {
		t.Fatal(err)
	}
	waitRunning(1)
	if err := m.Pause(ctx, id); err != nil {
		t.Fatal(err)
	}
	waitRunning(0)
	if err := m.Resume(ctx, id); err != nil {
		t.Fatal(err)
	}
	waitRunning(1)
	if err := m.Finish(ctx, id); err != nil && !errors.Is(err, meeting.ErrNoMeeting) {
		t.Fatal(err)
	}
	waitRunning(0)
	mu.Lock()
	defer mu.Unlock()
	if len(asked) != 2 || asked[0] != "us.zoom.xos" {
		t.Fatalf("asked %v, want the app at start and at resume", asked)
	}
}
