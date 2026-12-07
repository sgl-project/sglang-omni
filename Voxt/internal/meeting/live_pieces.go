package meeting

// A meeting is a long dictation (behavior.md 5.31c): its recognition
// stream recognises each track piece by piece while it records, as it
// does a long dictation (asr.EventPiece, Live.OnPiece), and the stream's
// rest when it ends. The final pass takes those lines and recognises only
// the audio after them; each piece's lines go to the correction as they
// land.

import (
	"context"
	"sync"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

// pieceGap is how far a piece may start past the last one's end and still
// carry on the track's lines (a stream restarted after a pause starts on
// the meeting's clock, not the archive's).
const pieceGap = time.Second

// livePieces is a recording meeting's tracks recognised so far.
type livePieces struct {
	meeting string
	cancel  context.CancelFunc
	ctx     context.Context
	wg      sync.WaitGroup
	mu      sync.Mutex
	tracks  map[Source]*pieceTrack
	all     bool // every track is recognised in pieces: the meeting can be summarised while it records

	sumMu       sync.Mutex
	windows     []summaryWindow
	summarising bool
	head        *summaryHead // the summary asked ahead of the end
	aheadAsks   int          // heads asked since the last window (session.HeadAsks at most)
}

// pieceTrack is one track's lines recognised so far, the sample they end
// at, and whether a gap stopped them (the final pass recognises the rest).
type pieceTrack struct {
	segs   []Segment
	done   int
	broken bool
}

// startLivePieces collects the lines of the tracks of the meeting id
// whose stream cuts pieces (TrackASR.Pieces) while it records; the
// system track of a diarised meeting waits for MTD at the end, and nil
// means no track qualifies or the meeting works only after it stops.
func (m *Manager) startLivePieces(id string, mode Mode) *livePieces {
	if !m.cfg.whileRecording() || m.cfg.ASR == nil {
		return nil
	}
	ctx, cancel := context.WithCancel(context.Background())
	l := &livePieces{meeting: id, ctx: ctx, cancel: cancel, tracks: map[Source]*pieceTrack{}}
	for _, src := range mode.Sources() {
		if src == SourceSystem && mode.Diarize() && m.cfg.Diarizer != nil {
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
	l.all = len(l.tracks) == len(mode.Sources())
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
		if o = m.startCorrectOverlap(id); o != nil {
			o.landed = func() { m.summariseSettled(l.ctx, l) }
		}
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
	m.cfg.livePieces, m.cfg.correctOverlap = l, o
}

// addPiece adds a piece of a track's stream to the meeting's pieces, then
// corrects its lines and summarises what has settled.
func (m *Manager) addPiece(seg Segment, expected *track) {
	m.mu.Lock()
	l := m.cfg.livePieces
	stale := expected != nil && m.tracks[seg.Source] != expected
	m.mu.Unlock()
	if l == nil || stale || !l.add(seg) {
		return
	}
	m.feedCorrection(l.meeting, []Segment{seg})
	m.summariseSettled(l.ctx, l) // the other track may have held lines back
}

// add appends seg to its track's lines while they carry on without a gap;
// true when it has text.
func (l *livePieces) add(seg Segment) bool {
	l.mu.Lock()
	defer l.mu.Unlock()
	tr := l.tracks[seg.Source]
	if tr == nil || tr.broken {
		return false
	}
	if start := samplesAt(seg.Start); start > tr.done+samplesAt(pieceGap) {
		tr.broken = true
		return false
	}
	tr.done = max(tr.done, samplesAt(seg.End))
	if seg.Text == "" {
		return false
	}
	tr.segs = append(tr.segs, seg)
	return true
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
func (m *Manager) dropLivePieces() {
	m.mu.Lock()
	l := m.cfg.livePieces
	m.cfg.livePieces = nil
	m.mu.Unlock()
	l.discard()
}

// take returns src's lines so far and the sample the final pass starts
// at; nil for a track recognised only at the end.
func (l *livePieces) take(src Source) ([]Segment, int) {
	if l == nil {
		return nil, 0
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	tr := l.tracks[src]
	if tr == nil {
		return nil, 0
	}
	return append([]Segment(nil), tr.segs...), tr.done
}

// discard stops the summary windows in flight: the meeting is over.
func (l *livePieces) discard() {
	if l != nil {
		l.cancel()
	}
}

// finalRequest is the file request a track's final pass sends, and the
// transcriber that writes Chinese in the track's script.
func finalRequest(ta TrackASR, rate int) (asr.FileTranscriber, asr.FileRequest) {
	return scriptedFile{ta.File, ta.Script}, asr.FileRequest{SampleRate: rate, Lang: ta.Lang, Prompt: ta.Prompt, Hints: ta.Hints, Format: "pcm"}
}
