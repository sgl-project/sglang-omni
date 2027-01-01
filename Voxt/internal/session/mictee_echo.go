package session

import (
	"context"
	"math"
	"slices"
	"sync"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/dsp"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

// SystemTrack observes only audio the meeting already requested. It does
// not start a capture or change either track the meeting receives.
func (t *MicTee) SystemTrack(audio Audio) Audio {
	return systemTrack{Audio: audio, ref: &t.playback}
}

type systemTrack struct {
	Audio
	ref *echoReference
}

// The helper's 100 ms frames have timestamps from one clock. Keep just
// enough to accommodate the echo delay and skew between the two streams.
type echoReference struct {
	mu      sync.Mutex
	frames  [4]proto.PCMParams
	changed chan struct{}
}

func (s systemTrack) Record(ctx context.Context, id string, p proto.CaptureParams, fn func(AudioEvent)) (proto.CaptureResult, error) {
	r := s.ref
	defer r.reset(id)
	return s.Audio.Record(ctx, id, p, func(ev AudioEvent) {
		if ev.Started != nil || ev.Restarted != nil {
			r.reset("")
		}
		if f := ev.PCM; f != nil && f.HostMS > 0 && (p.SampleRate == 0 || p.SampleRate == asr.SampleRate) {
			frame := *f
			frame.Job = id
			frame.Data = slices.Clone(f.Data)
			r.mu.Lock()
			copy(r.frames[:], r.frames[1:])
			r.frames[len(r.frames)-1] = frame
			if r.changed != nil {
				close(r.changed)
			}
			r.changed = nil
			r.mu.Unlock()
		}
		fn(ev)
	})
}

func (r *echoReference) reset(id string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if id != "" && r.frames[len(r.frames)-1].Job != id {
		return
	}
	clear(r.frames[:])
	if r.changed != nil {
		close(r.changed)
		r.changed = nil
	}
}

// suppress runs on the individual listener, never on the helper reader.
// Only the listener's private PCM can change. The system reference is
// local, transient and never sent to a personal speech provider.
func (r *echoReference) suppress(ctx context.Context, tap *micTap, mic *proto.PCMParams) {
	if mic.HostMS <= 0 {
		return
	}
	r.mu.Lock()
	frames := r.frames
	// A system frame may follow the mic frame it overlaps. Allow just
	// one frame for it, without holding up the meeting or waiting on a
	// stalled system stream.
	last := frames[len(frames)-1]
	end := mic.HostMS + 1000*float64(len(mic.Data))/asr.BytesPerSecond
	gap := end - last.HostMS - 1000*float64(len(last.Data))/asr.BytesPerSecond
	if last.HostMS == 0 {
		r.mu.Unlock()
		return
	}
	if gap > 1 && gap <= 110 {
		if r.changed == nil {
			r.changed = make(chan struct{})
		}
		changed := r.changed
		r.mu.Unlock()
		select {
		case <-ctx.Done():
			return
		case <-tap.stop:
			// Flush with the frames already available, even on the tail frame.
		case <-tap.ended:
		case <-changed:
			r.mu.Lock()
			frames = r.frames
			r.mu.Unlock()
		case <-time.After(110 * time.Millisecond):
		}
	} else {
		r.mu.Unlock()
	}
	const lookback = asr.SampleRate * 64 / 1000
	var playback []byte
	for _, f := range frames {
		offset := lookback + int(math.Round((f.HostMS-mic.HostMS)*asr.SampleRate/1000))
		if offset >= lookback+len(mic.Data)/2 || offset+len(f.Data)/2 <= 0 {
			continue
		}
		if playback == nil {
			playback = make([]byte, len(mic.Data)+2*lookback)
		}
		copy(playback[2*max(offset, 0):], f.Data[2*max(-offset, 0):])
	}
	if playback != nil {
		mic.Data = dsp.SuppressEcho(mic.Data, playback)
	}
}
