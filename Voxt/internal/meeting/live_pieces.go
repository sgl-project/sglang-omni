package meeting

// A meeting is a long dictation (behavior.md 5.31c): its recognition
// stream recognises each track piece by piece while it records, as it
// does a long dictation (asr.EventPiece, Live.OnPiece), and the stream's
// rest when it ends. The final pass takes those lines and recognises only
// the audio after them; each piece's lines go to the correction as they
// land.

import (
	"cmp"
	"context"
	"fmt"
	"slices"
	"sync"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

// pieceGap is how far a piece may start past the last one's end and still
// carry on the track's lines (a stream restarted after a pause starts on
// the meeting's clock, not the archive's).
const pieceGap = time.Second

// livePieces is a recording meeting's tracks recognised so far.
type livePieces struct {
	meeting string
	log     func(string) // Config.Log: a track whose pieces stop says so
	cancel  context.CancelFunc
	ctx     context.Context
	wg      sync.WaitGroup
	mu      sync.Mutex
	tracks  map[Source]*pieceTrack
	// merged: one stereo stream recognised both tracks (TrackASR.Stereo).
	// All its lines, mic lines included, are kept in the system pieceTrack.
	merged bool
}

// pieceTrack is one track's lines recognised so far, the sample they end
// at, and whether a gap stopped them (the final pass recognises the rest).
type pieceTrack struct {
	segs   []Segment
	done   int
	broken bool
	empty  []vad.Segment // the pieces with no words, in samples
	// started: the first piece has arrived. If it starts late because the
	// stream opened after the archive started, the gap is recorded as an
	// empty piece and recognised again only if it contains speech.
	started bool
}

// trackLocked returns the pieceTrack for src; in a merged meeting both
// sources share the system pieceTrack. Caller holds l.mu.
func (l *livePieces) trackLocked(src Source) *pieceTrack {
	if l.merged {
		return l.tracks[SourceSystem]
	}
	return l.tracks[src]
}

// startLivePieces collects the lines of the tracks of the meeting id
// whose stream cuts pieces (TrackASR.Pieces) while it records; the
// system track of a diarised meeting waits for MTD at the end when MTD is
// ready (installed, in the meeting's language), and nil
// means no track qualifies or the meeting works only after it stops.
func (m *Manager) startLivePieces(id string, mode Mode) *livePieces {
	if !m.cfg.whileRecording() || m.cfg.ASR == nil {
		return nil
	}
	ctx, cancel := context.WithCancel(context.Background())
	l := &livePieces{meeting: id, log: m.cfg.Log, ctx: ctx, cancel: cancel, tracks: map[Source]*pieceTrack{}}
	// Power-saving's route: system audio, and a full meeting's microphone, go
	// through the merged stream in every mode, after a mode change too.
	if ta, err := m.cfg.ASR(ctx, SourceSystem); err == nil && ta.Stereo != nil && ta.Pieces.Max > 0 {
		l.merged = true
		l.tracks[SourceSystem] = &pieceTrack{}
		return l
	}
	for _, src := range mode.Sources() {
		if src == SourceSystem && mode.Diarize() && m.cfg.Diarizer != nil && (m.cfg.DiarizerReady == nil || m.cfg.DiarizerReady()) {
			l.say("meeting %s: the system track waits for MTD: it is recognised after the meeting stops", id)
			continue
		}
		ta, err := m.cfg.ASR(ctx, src)
		if err != nil || ta.Streamer == nil || PickLivePath(ta.Caps) != LivePathStream || ta.Pieces.Max <= 0 {
			continue
		}
		l.tracks[src] = &pieceTrack{}
	}
	if len(l.tracks) == 0 {
		cancel()
		return nil
	}
	return l
}

// armWhileRecording starts the work a dictation does while it records:
// the pieces, and their correction when the summary follows the meeting
// on its own; nothing once the meeting has ended meanwhile.
func (m *Manager) armWhileRecording(id string, mode Mode) {
	l := m.startLivePieces(id, mode)
	if l == nil {
		return
	}
	var o *correctionOverlap
	if !m.cfg.Settings().NoAutoSummary {
		o = m.startCorrectOverlap(id)
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.id != id || (m.state != StateRecording && m.state != StatePaused) {
		l.discard()
		if o != nil {
			o.cancel()
		}
		return
	}
	m.setWork(id, l, o)
}

// endedWork is a meeting's pieces and correction, kept once the next
// meeting has taken cfg's slots.
type endedWork struct {
	l *livePieces
	o *correctionOverlap
}

// setWork makes l and o the work of meeting id, the one recording; the
// work in cfg's slots of a meeting still finishing moves to m.ended. m.mu
// is held.
func (m *Manager) setWork(id string, l *livePieces, o *correctionOverlap) {
	keep := func(prev string, w endedWork) {
		if prev == "" || prev == id {
			return
		}
		if m.ended == nil {
			m.ended = map[string]endedWork{}
		}
		e := m.ended[prev]
		e.l, e.o = cmp.Or(e.l, w.l), cmp.Or(e.o, w.o)
		m.ended[prev] = e
	}
	if p := m.cfg.livePieces; p != nil {
		keep(p.meeting, endedWork{l: p})
	}
	if p := m.cfg.correctOverlap; p != nil {
		keep(p.meeting, endedWork{o: p})
	}
	m.cfg.livePieces, m.cfg.correctOverlap = l, o
}

// piecesFor is meeting id's pieces, nil when it has none.
func (m *Manager) piecesFor(id string) *livePieces {
	m.mu.Lock()
	defer m.mu.Unlock()
	if l := m.cfg.livePieces; l != nil && l.meeting == id {
		return l
	}
	return m.ended[id].l
}

// overlapFor is meeting id's correction asked ahead, nil when it has none.
func (m *Manager) overlapFor(id string) *correctionOverlap {
	m.mu.Lock()
	defer m.mu.Unlock()
	if o := m.cfg.correctOverlap; o != nil && o.meeting == id {
		return o
	}
	return m.ended[id].o
}

// addPiece adds a piece of a track's stream to the meeting's pieces, then
// corrects its lines.
func (m *Manager) addPiece(seg Segment, expected *track) {
	m.mu.Lock()
	l := m.cfg.livePieces
	stale := expected != nil && m.tracks[seg.Source] != expected
	m.mu.Unlock()
	if l == nil || stale || !l.add(seg) {
		return
	}
	m.feedCorrection(l.meeting, []Segment{seg})
}

// add appends seg to its track's lines while they carry on without a gap;
// true when it has text.
func (l *livePieces) add(seg Segment) bool {
	l.mu.Lock()
	defer l.mu.Unlock()
	tr := l.trackLocked(seg.Source)
	if tr == nil || tr.broken {
		return false
	}
	if !tr.started {
		tr.started = true
		// A merged stream gets audio from the meeting start (mixer), so a late
		// first piece means lost audio; the gap check below then marks the
		// track broken and the final pass recognises both tracks.
		if start := samplesAt(seg.Start); !l.merged && start > tr.done+samplesAt(pieceGap) {
			tr.empty = append(tr.empty, vad.Segment{Start: tr.done, End: start})
			tr.done = start
		}
	}
	if start := samplesAt(seg.Start); start > tr.done+samplesAt(pieceGap) {
		tr.broken = true
		l.say("meeting %s: the %s track's pieces stop at %v, a gap to %v: the rest is recognised after the meeting stops",
			l.meeting, seg.Source, time.Duration(tr.done)*time.Second/asr.SampleRate, seg.Start)
		return false
	}
	tr.done = max(tr.done, samplesAt(seg.End))
	if seg.Text == "" {
		tr.empty = append(tr.empty, vad.Segment{Start: samplesAt(seg.Start), End: samplesAt(seg.End)})
		return false
	}
	tr.segs = append(tr.segs, seg)
	return true
}

func (l *livePieces) say(format string, args ...any) {
	if l.log != nil {
		l.log(fmt.Sprintf(format, args...))
	}
}

// samplesAt is how many samples of a track d is.
func samplesAt(d time.Duration) int { return int(d * asr.SampleRate / time.Second) }

// dropWhileRecordingLocked stops the pieces and their correction of a
// meeting thrown away. m.mu is held.
func (m *Manager) dropWhileRecordingLocked() {
	m.cfg.livePieces.discard()
	m.cfg.livePieces = nil
	if o := m.cfg.correctOverlap; o != nil && o.cancel != nil {
		o.cancel()
	}
	m.cfg.correctOverlap = nil
}

// dropLivePieces clears the pieces once the final pass has taken what
// they recognised (or failed).
func (m *Manager) dropLivePieces(id string) {
	m.mu.Lock()
	var l *livePieces
	if l = m.cfg.livePieces; l != nil && l.meeting == id {
		m.cfg.livePieces = nil
	} else if e, ok := m.ended[id]; ok {
		l, e.l = e.l, nil
		m.setEnded(id, e)
	}
	m.mu.Unlock()
	l.discard()
}

// setEnded keeps e as meeting id's ended work, or forgets it when empty.
// m.mu is held.
func (m *Manager) setEnded(id string, e endedWork) {
	if e.l == nil && e.o == nil {
		delete(m.ended, id)
	} else {
		m.ended[id] = e
	}
}

// take returns src's lines so far and the sample the final pass starts
// at; nil for a track recognised only at the end. If an empty piece
// overlaps speech, the final pass starts at that piece. In a merged
// meeting, take returns only the lines whose Source is src, up to tr.done,
// and ignores empty pieces: they come from the mix, so the speech of one
// track does not tell whether they missed anything.
func (l *livePieces) take(src Source, speech []vad.Segment) ([]Segment, int) {
	if l == nil {
		return nil, 0
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	tr := l.trackLocked(src)
	if tr == nil {
		return nil, 0
	}
	from := tr.done
	for _, e := range tr.empty {
		if l.merged {
			break
		}
		if slices.ContainsFunc(speech, func(s vad.Segment) bool { return s.Start < e.End && s.End > e.Start }) {
			from = e.Start
			break
		}
	}
	var head []Segment
	for _, s := range tr.segs {
		if samplesAt(s.End) <= from && (!l.merged || s.Source == src) {
			head = append(head, s)
		}
	}
	return head, from
}

// scanFrom is where the final pass must look for speech in the track: from
// the first piece that came back empty over speech (speech says whether a
// span of samples has some), which take then recognises again, else from
// where the pieces end. 0 for a track without pieces.
func (l *livePieces) scanFrom(src Source, speech func(from, to int) bool) int {
	if l == nil {
		return 0
	}
	l.mu.Lock()
	tr := l.trackLocked(src)
	if tr == nil {
		l.mu.Unlock()
		return 0
	}
	done, empty := tr.done, slices.Clone(tr.empty)
	if l.merged {
		empty = nil // empty pieces come from the mix; see take
	}
	l.mu.Unlock()
	for _, e := range empty {
		if speech(e.Start, e.End) {
			return e.Start
		}
	}
	return done
}

// isMerged reports whether one stereo stream recognised both tracks.
func (l *livePieces) isMerged() bool { return l != nil && l.merged }

// has says whether the track's lines came in while it recorded; the
// final pass then only finishes them, without MTD.
func (l *livePieces) has(src Source) bool {
	if l == nil {
		return false
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.trackLocked(src) != nil
}

// discard stops the pieces' work in flight: the meeting is over.
func (l *livePieces) discard() {
	if l != nil {
		l.cancel()
	}
}

// finalRequest is the file request a track's final pass sends, and the
// transcriber that writes Chinese in the track's script and the
// dictionary's terms.
func finalRequest(ta TrackASR, rate int) (asr.FileTranscriber, asr.FileRequest) {
	return scriptedFile{ta.File, ta.Script, ta.Spoken}, asr.FileRequest{SampleRate: rate, Lang: ta.Lang, Prompt: ta.Prompt, Hints: ta.Hints, Format: "pcm"}
}
