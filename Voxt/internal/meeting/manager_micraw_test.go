package meeting_test

import (
	"context"
	"encoding/binary"
	"os"
	"path/filepath"
	"reflect"
	"sync/atomic"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
)

// With MicRaw, mic.raw.wav keeps the microphone as heard for the whole
// meeting: the helper's raw copy while the echo is cancelled, and the
// frame itself once the setting turned cancelling off (a resume after the
// change); without MicRaw there is no file and no raw copy is asked for.
func TestManagerKeepsMicRawForTheWholeMeeting(t *testing.T) {
	pcm := func(v int16, ms int) []byte {
		out := make([]byte, 2*ms*asr.SampleRate/1000)
		for i := 0; i < len(out); i += 2 {
			binary.LittleEndian.PutUint16(out[i:], uint16(v))
		}
		return out
	}
	for _, micRaw := range []bool{true, false} {
		ctx := context.Background()
		dir := t.TempDir()
		s, err := sqlitestore.Open(ctx, filepath.Join(dir, "db"))
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { s.Close() })
		mic, sys := newFakeAudio(pcm(1, 100)), newFakeAudio(pcm(5, 100))
		mic.raw = pcm(2, 100)
		mic.hostMS = []float64{1000, 90_000}
		sys.hostMS = []float64{1000, 90_000}
		var noEcho atomic.Bool
		m := meeting.NewManager(meeting.Config{
			Mic: mic, System: sys, Store: s.Meetings(), Dir: filepath.Join(dir, "meetings"),
			Now:       newFakeClock(time.Unix(1_700_000_000, 0)).Now,
			Settings:  func() settings.Meeting { return settings.Meeting{NoEchoCancel: noEcho.Load()} },
			Privacy:   func() settings.Privacy { return settings.Privacy{KeepHistory: true, KeepAudio: true} },
			FreeSpace: func(string) (int64, error) { return meeting.DiskMinStartBytes() + 1, nil },
			MicRaw:    micRaw,
		})
		id, err := m.Start(ctx, meeting.StartRequest{Mode: meeting.ModeMeeting})
		if err != nil {
			t.Fatal(err)
		}
		if err := m.Pause(ctx, id); err != nil {
			t.Fatal(err)
		}
		noEcho.Store(true)
		if err := m.Resume(ctx, id); err != nil {
			t.Fatal(err)
		}
		if err := m.Finish(ctx, id); err != nil {
			t.Fatal(err)
		}
		want := []proto.CaptureParams{{EchoCancel: true, EchoRaw: micRaw}, {}}
		if !reflect.DeepEqual(mic.params, want) {
			t.Errorf("MicRaw %v: mic params %+v, want %+v", micRaw, mic.params, want)
		}
		path := filepath.Join(dir, "meetings", id, "mic.raw.wav")
		if !micRaw {
			if _, err := os.Stat(path); !os.IsNotExist(err) {
				t.Errorf("MicRaw off: mic.raw.wav exists (%v)", err)
			}
			continue
		}
		got, err := meeting.WAVRuns(path)
		if err != nil {
			t.Fatal(err)
		}
		if want := "2×100 1×100"; got != want {
			t.Errorf("mic.raw.wav: %q, want %q", got, want)
		}
	}
}
