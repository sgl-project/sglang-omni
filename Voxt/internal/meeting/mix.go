package meeting

import (
	"cmp"
	"context"
	"encoding/binary"
	"fmt"
	"slices"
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
// stereo frames (microphone left, system right) to the meeting's merged
// stream. A frame is pushed once both tracks reach it, or once one track lags
// by mixLag. A track the mode does not record, or whose capture was lost, is
// silence, never waited for. Both track pumps call add; pushes happen one at
// a time, in order. Audio before the stream is attached is buffered.
// Lock order: mixer.mu, then Manager.mu (push commits lines). Never call
// a mixer method while holding Manager.mu.
type mixer struct {
	mu     sync.Mutex
	push   func(stereo, mono []byte, at int64) // nil until attach
	tracks func(mic, system bool)              // tells the stream which channels carry audio
	mode   [2]bool                             // the tracks the mode records
	lost   [2]bool                             // tracks whose capture ended until it sends audio again
	want   [2]bool                             // mode and not lost: the tracks waited for and sent
	base   int64                               // the archive sample the next frame starts at; -1 before the first
	buf    [2][]int16                          // from base on
	filled [2]int64                            // where each track's audio ends, in archive samples
	closed bool
}

func newMixer() *mixer { return &mixer{base: -1, mode: [2]bool{true, true}, want: [2]bool{true, true}} }

// newMixerFor is the mixer of a meeting in mode.
func newMixerFor(mode Mode) *mixer {
	x := newMixer()
	x.mode = [2]bool{slices.Contains(mode.Sources(), SourceMic), slices.Contains(mode.Sources(), SourceSystem)}
	x.want = x.mode
	return x
}

// attach sets push and tracks, tells the stream the channels, and
// immediately pushes the buffered audio.
func (x *mixer) attach(push func(stereo, mono []byte, at int64), tracks func(mic, system bool)) {
	x.mu.Lock()
	defer x.mu.Unlock()
	x.push, x.tracks = push, tracks
	if tracks != nil {
		tracks(x.want[0], x.want[1])
	}
	if x.base >= 0 && !x.closed {
		x.emit(x.ready())
	}
}

// setTracks follows a mode change: only the tracks the mode records are
// waited for and sent from here.
func (x *mixer) setTracks(mic, system bool) {
	x.mu.Lock()
	defer x.mu.Unlock()
	x.mode = [2]bool{mic, system}
	x.apply()
}

// lose marks src's capture as ended: the mix goes on without waiting for it
// until it sends audio again.
func (x *mixer) lose(src Source) {
	x.mu.Lock()
	defer x.mu.Unlock()
	x.lost[channel(src)] = true
	x.apply()
}

// apply sends the frames so far as before, then waits for and sends the
// tracks the mode records and has not lost.
func (x *mixer) apply() {
	want := [2]bool{x.mode[0] && !x.lost[0], x.mode[1] && !x.lost[1]}
	if x.closed || x.want == want {
		return
	}
	x.emit(x.ready())
	for c, on := range want {
		if !on && x.base >= 0 { // what a stopped track had ahead of the other is not sent
			x.buf[c], x.filled[c] = nil, x.base
		}
	}
	x.want = want
	if x.tracks != nil {
		x.tracks(want[0], want[1])
	}
	x.emit(x.ready())
}

// ready returns the archive sample up to which frames can be pushed: the
// lower of the two track ends, or the higher one minus mixLag if that is
// later; the end of the only track the mode records.
func (x *mixer) ready() int64 {
	switch {
	case x.want[0] && !x.want[1]:
		return x.filled[0]
	case x.want[1] && !x.want[0]:
		return x.filled[1]
	}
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
	c := channel(src)
	if x.closed || !x.mode[c] { // the stream was told it is silence
		return
	}
	if x.lost[c] { // its capture is back
		x.lost[c] = false
		x.apply()
	}
	n := int64(len(pcm) / 2)
	start := end - n
	if x.base < 0 {
		x.base = start
		x.filled = [2]int64{start, start}
	}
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

// openMerged gives a meeting on Power-saving's route its merged stream, if
// it has none yet: one stream for both tracks in every mode, which ends only
// when no track records (stopTracksLocked). owner's audio goes to its mixer.
func (m *Manager) openMerged(ctx context.Context, ta TrackASR, owner *track) error {
	m.mu.Lock()
	m.ownSpeakers = true
	if owner != nil {
		owner.mixed = true
	}
	// SetMode starts the new mode's tracks before it switches.
	have, mode, id := m.merged != nil, cmp.Or(m.nextMode, m.mode), m.id
	// Its streams after a pause keep the speakers' numbers.
	ta.StreamReq.Speakers = id
	m.mu.Unlock()
	if have {
		return nil
	}
	tr, err := m.openTranscriber(ctx, ta, SourceSystem, "", nil, true)
	if err != nil {
		return err
	}
	x := newMixerFor(mode)
	tr.mix, tr.ended = x, make(chan struct{})
	x.attach(tr.mergedPush(ctx), tr.live.SetChannels) // no audio reaches it before m.mix is set
	m.mu.Lock()
	dup := m.merged != nil // another track opened one meanwhile
	stale := m.id != id || owner != nil && (m.tracks[owner.src] != owner || owner.stopping)
	if !dup && !stale {
		m.merged, m.mix = tr, x
	}
	m.mu.Unlock()
	if dup || stale { // dropped unheard: no Final, so no lines
		tr.closeVADStream()
		tr.live.stream.Close()
	}
	if stale { // paused or ended while the stream opened
		return fmt.Errorf("meeting: the track stopped while its stream opened")
	}
	return nil
}

// closeMix ends the merged stream's mix as it finishes: the audio left goes
// out and both tracks' live text, which was this stream's, goes. The func it
// returns lets the meeting forget the stream once its last lines are in.
func (tr *trackTranscriber) closeMix() func() {
	m := tr.mgr
	m.mu.Lock()
	if m.mix == tr.mix {
		m.mix = nil
	}
	m.mu.Unlock()
	tr.mix.close()
	m.updateMergedLive("", "")
	return func() {
		m.mu.Lock()
		if m.merged == tr {
			m.merged = nil
		}
		m.mu.Unlock()
	}
}

// endingMergedLocked: the merged stream ends with the last track that
// records, when these pending ones stop; end says this stop ends it, else
// another one is ending it.
func (m *Manager) endingMergedLocked(pending []*track) (merged *trackTranscriber, end bool) {
	merged = m.merged
	for _, tr := range m.tracks {
		if !slices.Contains(pending, tr) {
			merged = nil
		}
	}
	if merged != nil && !merged.ending {
		merged.ending, end = true, true
	}
	return merged, end
}

// endMerged ends merged after the tracks' last audio reached its mixer, or
// waits for the stop that ends it.
func endMerged(merged *trackTranscriber, end bool) {
	switch {
	case end:
		_ = merged.finish(context.Background())
		close(merged.ended)
	case merged != nil:
		<-merged.ended
	}
}

// loseMixed tells the merged stream that tr's capture ended: it goes on
// without the track until its audio is back.
func (m *Manager) loseMixed(tr *track) {
	m.mu.Lock()
	mix := m.mix
	if !tr.mixed || m.tracks[tr.src] != tr || tr.stopping { // stopped or replaced meanwhile
		mix = nil
	}
	m.mu.Unlock()
	if mix != nil {
		mix.lose(tr.src)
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
		tr.mgr.updateMergedLive(spokenAs(inScript(tr.live.LiveText(), "", tr.script), tr.spoken), tr.live.LiveSpeaker())
	}
}

// updateMergedLive shows the merged live text on the mic track when the
// speaker is "me", else on the system track.
func (m *Manager) updateMergedLive(text, speaker string) {
	src := SourceSystem
	if speaker == "me" {
		src = SourceMic
	}
	m.mu.Lock()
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
