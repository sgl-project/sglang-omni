package meeting

import (
	"context"
	"encoding/binary"
	"sync"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

// mixLag is how far one track may fall behind before the mix continues
// with silence for it, so a stalled track does not hold up the captions.
const mixLag = 3 * asr.SampleRate / 2

// mixHold is the most audio the mixer buffers before a stream is attached;
// older audio is dropped.
const mixHold = 2 * 60 * asr.SampleRate

// mixer aligns the two meeting tracks by archive sample position and pushes
// stereo frames (microphone left, system right) to a stereo stream. A frame
// is pushed once both tracks reach it, or once one track lags by mixLag.
// Both track pumps call add; pushes happen one at a time, in order.
// The mixer is created when the mic track starts and buffers audio until
// the stream is attached, so the stream starts at the meeting start.
// Lock order: mixer.mu, then Manager.mu (push commits lines). Never call
// a mixer method while holding Manager.mu.
type mixer struct {
	mu     sync.Mutex
	push   func(stereo, mono []byte, at int64) // nil until attach
	base   int64                               // the archive sample the next frame starts at; -1 before the first
	buf    [2][]int16                          // from base on
	filled [2]int64                            // where each track's audio ends, in archive samples
	closed bool
}

func newMixer() *mixer { return &mixer{base: -1} }

// attach sets push and immediately pushes the buffered audio.
func (x *mixer) attach(push func(stereo, mono []byte, at int64)) {
	x.mu.Lock()
	defer x.mu.Unlock()
	x.push = push
	if x.base >= 0 && !x.closed {
		x.emit(x.ready())
	}
}

// ready returns the archive sample up to which frames can be pushed: the
// lower of the two track ends, or the higher one minus mixLag if that is later.
func (x *mixer) ready() int64 {
	ready := min(x.filled[0], x.filled[1])
	if lead := max(x.filled[0], x.filled[1]); lead-ready > mixLag {
		ready = lead - mixLag
	}
	return ready
}

func channel(src Source) int {
	if src == SourceSystem {
		return 1
	}
	return 0
}

// add stores a PCM16 chunk of src that ends at archive sample end, then
// pushes the frames that are ready.
func (x *mixer) add(src Source, pcm []byte, end int64) {
	x.mu.Lock()
	defer x.mu.Unlock()
	if x.closed {
		return
	}
	n := int64(len(pcm) / 2)
	start := end - n
	if x.base < 0 {
		x.base = start
		x.filled = [2]int64{start, start}
	}
	c := channel(src)
	for i := int64(0); i < n; i++ {
		at := start + i - x.base
		if at < 0 {
			continue
		}
		for int64(len(x.buf[c])) <= at {
			x.buf[c] = append(x.buf[c], 0)
		}
		x.buf[c][at] = int16(binary.LittleEndian.Uint16(pcm[2*i:]))
	}
	x.filled[c] = max(x.filled[c], end)
	if x.push == nil {
		if lead := max(x.filled[0], x.filled[1]); lead-x.base > mixHold {
			x.drop(lead - mixHold)
		}
		return
	}
	x.emit(x.ready())
}

// drop discards the frames before archive sample to.
func (x *mixer) drop(to int64) {
	n := to - x.base
	for c := range x.buf {
		x.buf[c] = x.buf[c][min(n, int64(len(x.buf[c]))):]
	}
	x.base = to
}

// emit pushes the frames before archive sample to.
func (x *mixer) emit(to int64) {
	n := to - x.base
	if n <= 0 || x.push == nil {
		return
	}
	stereo := make([]byte, 4*n)
	mono := make([]byte, 2*n)
	for i := int64(0); i < n; i++ {
		var l, r int32
		if i < int64(len(x.buf[0])) {
			l = int32(x.buf[0][i])
		}
		if i < int64(len(x.buf[1])) {
			r = int32(x.buf[1][i])
		}
		binary.LittleEndian.PutUint16(stereo[4*i:], uint16(int16(l)))
		binary.LittleEndian.PutUint16(stereo[4*i+2:], uint16(int16(r)))
		binary.LittleEndian.PutUint16(mono[2*i:], uint16(int16(max(-32768, min(32767, l+r)))))
	}
	at := x.base
	x.drop(to)
	x.push(stereo, mono, at)
}

// close pushes the remaining audio, padding the shorter track with silence.
// Chunks added after close are dropped.
func (x *mixer) close() {
	x.mu.Lock()
	defer x.mu.Unlock()
	if x.closed {
		return
	}
	x.closed = true
	if x.base >= 0 {
		x.emit(max(x.filled[0], x.filled[1]))
	}
}

// mergedPush returns the push function of the merged stream. at is the
// archive sample of the first frame; the stream timeline starts there.
// Push errors are ignored, as in onPCM.
func (tr *trackTranscriber) mergedPush(ctx context.Context) func(stereo, mono []byte, at int64) {
	return func(stereo, mono []byte, at int64) {
		if tr.live == nil {
			return
		}
		if tr.pcmBytes == 0 {
			tr.marksMu.Lock()
			tr.marks = []archiveMark{{0, at}}
			tr.marksMu.Unlock()
			tr.timeBase = time.Duration(at) * time.Second / asr.SampleRate
		}
		tr.pcmBytes += int64(len(mono))
		_ = tr.live.PushStereo(ctx, stereo, mono)
		tr.mgr.updateMergedLive(inScript(tr.live.LiveText(), "", tr.script), tr.live.LiveSpeaker(), tr.owner)
	}
}

// updateMergedLive shows the merged live text on the mic track when the
// speaker is "me", else on the system track.
func (m *Manager) updateMergedLive(text, speaker string, expected *track) {
	src := SourceSystem
	if speaker == "me" {
		src = SourceMic
	}
	m.mu.Lock()
	if expected != nil && m.tracks[expected.src] != expected {
		m.mu.Unlock()
		return
	}
	live := map[Source]string{} // new maps, so earlier snapshots stay unchanged
	for k, v := range m.snap.Live {
		if k != SourceMic && k != SourceSystem {
			live[k] = v
		}
	}
	speakers := map[Source]string{}
	if text != "" {
		live[src] = text
		speakers[src] = speaker
	}
	m.snap.Live, m.snap.LiveSpeakers, m.snap.StreamSpeakers = live, speakers, text != ""
	s := m.snap
	m.mu.Unlock()
	m.notify(s)
}
