package session

import (
	"bytes"
	"context"
	"encoding/binary"
	"math/rand/v2"
	"testing"
	"testing/synctest"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

// The meeting and speaker tracks stay intact. The personal listener sees
// only its own cleaned copy, aligned by capture time across two frames.
func TestMicTeeMeetingEcho(t *testing.T) {
	mic, sys := &teeMic{began: make(chan string, 1)}, &teeMic{began: make(chan string, 1)}
	tee := &MicTee{Audio: mic}
	system := tee.SystemTrack(sys)
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	record := func(audio Audio, id string) (chan AudioEvent, chan error) {
		events := make(chan AudioEvent, 8)
		done := make(chan error, 1)
		go func() {
			_, err := audio.Record(ctx, id, proto.CaptureParams{}, func(ev AudioEvent) { events <- ev })
			done <- err
		}()
		select {
		case ev := <-events:
			if ev.Started == nil {
				t.Fatalf("no start: %s", id)
			}
		case <-ctx.Done():
			t.Fatal(ctx.Err())
		}
		return events, done
	}
	next := func(ch chan AudioEvent) []byte {
		t.Helper()
		select {
		case ev := <-ch:
			return ev.PCM.Data
		case <-ctx.Done():
			t.Fatal(ctx.Err())
			return nil
		}
	}
	original, micDone := record(tee, "mic")
	playback, sysDone := record(system, "system")
	heard, listenerDone := record(tee.Listener(), "listener")
	rng := rand.New(rand.NewPCG(97, 2))
	data := make([]byte, 6400)
	for i := 0; i < len(data); i += 2 {
		binary.LittleEndian.PutUint16(data[i:], uint16(rng.Uint32()))
	}
	for i := 0; i < 2; i++ {
		frame := data[i*3200 : (i+1)*3200]
		sys.emit(AudioEvent{PCM: &proto.PCMParams{Job: "system", HostMS: 1000 + float64(i)*100, Data: frame}})
		if !bytes.Equal(next(playback), frame) {
			t.Fatal("meeting playback changed")
		}
	}
	// 12 ms of acoustic delay. The mic frame straddles both system frames.
	speech := bytes.Clone(data[1216:4416])
	emit := func(host float64) {
		mic.emit(AudioEvent{PCM: &proto.PCMParams{Job: "mic", HostMS: host, Data: bytes.Clone(speech)}})
		if !bytes.Equal(next(original), speech) {
			t.Fatal("meeting microphone changed")
		}
	}
	emit(1050)
	if !bytes.Equal(next(heard), make([]byte, len(speech))) {
		t.Fatal("listener still hears the delayed copy")
	}
	emit(0)
	if !bytes.Equal(next(heard), speech) {
		t.Fatal("changed a frame without a timestamp")
	}
	if err := system.Stop(ctx, "system"); err != nil {
		t.Fatal(err)
	}
	if err := <-sysDone; err != nil {
		t.Fatal(err)
	}
	emit(1050)
	if !bytes.Equal(next(heard), speech) {
		t.Fatal("used playback after the track stopped")
	}
	if err := tee.Stop(ctx, "mic"); err != nil {
		t.Fatal(err)
	}
	if err := <-micDone; err != nil {
		t.Fatal(err)
	}
	if err := <-listenerDone; err != nil {
		t.Fatal(err)
	}
}

// A lagging output track may cost the listener up to one frame while
// recording. A user stop or the meeting ending must flush immediately.
func TestMicTeeEchoWaitEndsWithRecording(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		var playback echoReference
		playback.frames[3] = proto.PCMParams{HostMS: 1000, Data: make([]byte, 3200)}
		for _, ending := range []string{"stop", "meeting ends", "output stalls"} {
			tap := &micTap{stop: make(chan struct{}), ended: make(chan struct{})}
			mic := proto.PCMParams{HostMS: 1100, Data: make([]byte, 3200)}
			start := time.Now()
			done := make(chan struct{})
			go func() { playback.suppress(t.Context(), tap, &mic); close(done) }()
			synctest.Wait()
			select {
			case <-done:
				t.Fatal("did not wait for a late playback frame")
			default:
			}
			var want time.Duration
			switch ending {
			case "stop":
				close(tap.stop)
			case "meeting ends":
				close(tap.ended)
			case "output stalls":
				want = 110 * time.Millisecond
			}
			<-done
			if d := time.Since(start); d != want {
				t.Fatalf("%s: waited %v, want %v", ending, d, want)
			}
		}
	})
}
