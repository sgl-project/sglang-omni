package meeting

import (
	"cmp"
	"context"
	"fmt"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

const maxSnapshotSegments = 200

// TrackASR is one track's live recognition backend (stream and/or file).
type TrackASR struct {
	Caps      asr.Caps
	Streamer  asr.Streamer
	File      asr.FileTranscriber
	StreamReq asr.StreamRequest
	Lang      string
	Prompt    string
	Hints     []string
	VAD       vad.ModelStream // optional Silero stream for Speech / Cutter
	VADModel  vad.Model       // optional Silero model opened per live track
	// Script is the script Chinese is written in, "zh-Hans" or "zh-Hant"
	// ("": the speech model's), whatever Lang leaves to the model.
	Script string
	// Pieces is how dictation cuts a long recording with this model
	// (asr.PieceCutter, with the Speech pieces rows); the final pass cuts
	// each track the same way. Zero: the model has none, PlanChunks.
	Pieces asr.Pieces
	// SentencePieces: the stream ends each sentence with a piece, and each
	// partial re-recognises the whole open sentence (voxtnew-ane). Live
	// captions then commit at pieces (Live.PieceCommits).
	SentencePieces bool
	// OwnVAD: the recogniser runs its own VAD (Silero in voxtnew-ane). The
	// track opens no VAD, and the final pass cuts the remaining audio by energy.
	OwnVAD bool
	// Stereo opens both tracks as one stream: microphone left, system audio
	// right, aligned by the archive (mixer). Each piece carries a speaker.
	// When set, the meeting recognises every mode there, with no echo to
	// drop; a track the mode does not record, or whose capture was lost, is
	// silence the stream does not analyse.
	Stereo asr.Streamer
}

type trackTranscriber struct {
	mgr      *Manager
	owner    *track
	src      Source
	job      string
	path     LivePath
	live     *Live
	cutter   Cutter
	closeVAD func()
	file     asr.FileTranscriber
	fileReq  asr.FileRequest
	silero   bool   // the live detector is Silero: it decides Quiet (noteSpeech)
	mix      *mixer // set on the meeting's merged stream; receives audio of both tracks
	// ending and ended: one stopTracksLocked ends the merged stream, others wait for it.
	ending   bool // under Manager.mu
	ended    chan struct{}
	script   string // TrackASR.Script
	pcmBytes int64
	timeBase time.Duration
	// marks place the stream's audio in the archive, which pads gaps and
	// cuts overlaps by the frames' times (Archive.WriteAt).
	marksMu sync.Mutex
	marks   []archiveMark

	utterCh  chan Utterance
	stop     chan struct{}
	wg       sync.WaitGroup
	queueDur time.Duration
}

// newTrackTranscriber makes the transcriber for src. owner (nil in tests)
// is set before any audio arrives, including audio from the mixer.
func (m *Manager) newTrackTranscriber(ctx context.Context, src Source, job string, owner *track) (*trackTranscriber, error) {
	if m.cfg.ASR == nil {
		return nil, nil
	}
	ta, err := m.cfg.ASR(ctx, src)
	if err != nil {
		return nil, err
	}
	if ta.Stereo != nil {
		return nil, m.openMerged(ctx, ta, owner)
	}
	return m.openTranscriber(ctx, ta, src, job, owner, false)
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
	if dup || stale {
		tr.closeVADStream()
		_ = tr.live.Finish(ctx)
	}
	if stale { // paused or ended while the stream opened
		return fmt.Errorf("meeting: the track stopped while its stream opened")
	}
	return nil
}

// openTranscriber makes src's transcriber, or with merged the meeting's
// merged stream (TrackASR.Stereo).
func (m *Manager) openTranscriber(ctx context.Context, ta TrackASR, src Source, job string, owner *track, merged bool) (*trackTranscriber, error) {
	tr := &trackTranscriber{mgr: m, src: src, job: job, script: ta.Script, owner: owner}
	vadStream := ta.VAD
	if vadStream == nil && !ta.OwnVAD {
		vadModel := ta.VADModel
		if vadModel == nil {
			vadModel = m.cfg.VAD
		}
		if vadModel != nil {
			if ms, err := vadModel.Open(ctx); err == nil {
				vadStream = ms
				tr.closeVAD = ms.Close
			}
		}
	}
	tr.silero = vadStream != nil
	path := PickLivePath(ta.Caps)
	tr.path = path
	// A file request's, and the filter the stream's pieces go through too.
	tr.fileReq = asr.FileRequest{SampleRate: asr.SampleRate, Lang: ta.Lang, Prompt: ta.Prompt, Hints: ta.Hints, Format: "pcm"}
	switch path {
	case LivePathStream:
		if ta.Streamer == nil {
			tr.closeVADStream()
			return nil, fmt.Errorf("meeting: stream ASR missing for %s", src)
		}
		streamer := ta.Streamer
		if merged {
			streamer = ta.Stereo
		}
		live := &Live{
			Clock:        m.cfg.Now,
			Streamer:     streamer,
			Req:          ta.StreamReq,
			Source:       src,
			Speech:       NewSpeech(asr.SampleRate, vadStream),
			OnCommit:     tr.emit,
			OnPiece:      tr.piece,
			PieceCommits: ta.SentencePieces,
			KeepStream:   merged,
		}
		if err := live.Open(ctx); err != nil {
			tr.closeVADStream()
			return nil, err
		}
		tr.live = live
	default:
		if ta.File == nil {
			tr.closeVADStream()
			return nil, fmt.Errorf("meeting: file ASR missing for %s", src)
		}
		tr.cutter.SetModel(vadStream)
		tr.file = scriptedFile{ta.File, ta.Script}
		tr.utterCh = make(chan Utterance, 8)
		tr.stop = make(chan struct{})
		tr.wg.Add(1)
		go tr.fileWorker(ctx)
	}
	if !merged { // the merged stream's starts at its first frame (mergedPush)
		tr.refreshTimeBase()
	}
	return tr, nil
}

func (tr *trackTranscriber) refreshTimeBase() {
	tr.timeBase = tr.mgr.timeline.At(tr.src, tr.job, tr.pcmBytes)
}

func (tr *trackTranscriber) onPCM(ctx context.Context, pcm []byte) error {
	tr.pcmBytes += int64(len(pcm))
	if tr.live != nil {
		was := tr.live.spoke()
		if err := tr.live.Push(ctx, pcm); err != nil {
			return err
		}
		if tr.silero && tr.live.spoke() != was {
			tr.mgr.noteSpeech()
		}
		tr.updateLive(inScript(tr.live.LiveText(), "", tr.script))
		return nil
	}
	for _, u := range tr.cutter.Push(pcm) {
		dur := u.End - u.Start
		tr.queueDur += dur
		tr.mgr.noteBacklog(tr.queueDur)
		select {
		case tr.utterCh <- u:
		case <-ctx.Done():
			return ctx.Err()
		}
	}
	return nil
}

func (tr *trackTranscriber) closeVADStream() {
	if tr.closeVAD != nil {
		tr.closeVAD()
		tr.closeVAD = nil
	}
}

func (tr *trackTranscriber) finish(ctx context.Context) error {
	defer tr.closeVADStream()
	if tr.mix != nil {
		tr.mgr.mu.Lock()
		if tr.mgr.mix == tr.mix {
			tr.mgr.mix = nil
		}
		tr.mgr.mu.Unlock()
		tr.mix.close()
		tr.mgr.updateMergedLive("", "", tr) // both tracks' live text was this stream's
		// Its last lines are in once it finished.
		defer func() {
			tr.mgr.mu.Lock()
			if tr.mgr.merged == tr {
				tr.mgr.merged = nil
			}
			tr.mgr.mu.Unlock()
		}()
	}
	if tr.live != nil {
		tr.updateLive("")
		return tr.live.Finish(ctx)
	}
	for _, u := range tr.cutter.Flush() {
		select {
		case tr.utterCh <- u:
		case <-ctx.Done():
			return ctx.Err()
		}
	}
	close(tr.stop)
	tr.wg.Wait()
	return nil
}

func (tr *trackTranscriber) emit(seg Segment) {
	tr.mgr.commitSegment(tr.place(seg), tr)
}

// currentLocked: its lines still belong to the meeting, as its track, or the
// meeting's merged stream, was not replaced (under Manager.mu).
func (tr *trackTranscriber) currentLocked() bool {
	if tr.mix != nil {
		return tr.mgr.merged == tr
	}
	return tr.owner == nil || tr.mgr.tracks[tr.src] == tr.owner
}

// archiveMark: from the stream's byte bytes on, its sample n is the
// archive's sample n+delta.
type archiveMark struct{ bytes, delta int64 }

// noteArchive notes where the archive put the chunk of n bytes the
// stream gets next: it ends at sample end.
func (tr *trackTranscriber) noteArchive(n int, end int64) {
	delta := end - (tr.pcmBytes+int64(n))/2
	tr.marksMu.Lock()
	defer tr.marksMu.Unlock()
	if k := len(tr.marks); k == 0 || abs64(delta-tr.marks[k-1].delta) > archiveSlack {
		tr.marks = append(tr.marks, archiveMark{tr.pcmBytes, delta})
	}
}

// archiveAt is where the stream's audio at d lands in the archive; false
// without an archive.
func (tr *trackTranscriber) archiveAt(d time.Duration) (time.Duration, bool) {
	b := int64(d) * asr.BytesPerSecond / int64(time.Second)
	tr.marksMu.Lock()
	defer tr.marksMu.Unlock()
	i := sort.Search(len(tr.marks), func(i int) bool { return tr.marks[i].bytes > b }) - 1
	if i < 0 {
		return 0, false
	}
	return time.Duration(b/2+tr.marks[i].delta) * time.Second / asr.SampleRate, true
}

func abs64(n int64) int64 { return max(n, -n) }

// piece hands a piece of the stream's final text to the meeting's pieces,
// placed where the final pass finds its audio.
func (tr *trackTranscriber) piece(seg Segment) {
	from, to := seg.Start, seg.End
	seg = tr.place(seg)
	if at, ok := tr.archiveAt(from); ok {
		seg.Start = at
		seg.End, _ = tr.archiveAt(to)
	}
	// The final pass's filter: a line that only repeats the prompt or the
	// dictionary is no words.
	seg.Text = sanitizeSegmentText(collapseLoops(seg.Text), tr.fileReq, true)
	tr.mgr.addPiece(seg, tr)
}

// place puts a line of the stream on the meeting's timeline, in its script.
func (tr *trackTranscriber) place(seg Segment) Segment {
	seg.Text = inScript(seg.Text, "", tr.script)
	seg.Start += tr.timeBase
	seg.End += tr.timeBase
	if seg.Source == SourceMic {
		seg.Speaker = "me"
	}
	return seg
}

func (tr *trackTranscriber) fileWorker(ctx context.Context) {
	defer tr.wg.Done()
	for {
		select {
		case <-tr.stop:
			for {
				select {
				case u := <-tr.utterCh:
					tr.transcribeFile(ctx, u)
				default:
					return
				}
			}
		case u := <-tr.utterCh:
			tr.queueDur -= u.End - u.Start
			if tr.queueDur < 0 {
				tr.queueDur = 0
			}
			tr.mgr.noteBacklog(tr.queueDur)
			tr.transcribeFile(ctx, u)
		}
	}
}

func (tr *trackTranscriber) transcribeFile(ctx context.Context, u Utterance) {
	req := tr.fileReq
	req.Audio = u.PCM
	res, err := tr.file.Transcribe(ctx, req)
	if err != nil {
		return
	}
	text := sanitizeSegmentText(res.Text, tr.fileReq, true)
	if text == "" {
		return
	}
	seg := Segment{
		ID:      core.NewID(tr.mgr.cfg.Now()),
		Source:  tr.src,
		Start:   tr.timeBase + u.Start,
		End:     tr.timeBase + u.End,
		Text:    text,
		Final:   false,
		Speaker: "",
	}
	if tr.src == SourceMic {
		seg.Speaker = "me"
	}
	tr.mgr.commitSegment(seg, tr)
}

func (tr *trackTranscriber) updateLive(text string) {
	m, src := tr.mgr, tr.src
	m.mu.Lock()
	if !tr.currentLocked() {
		m.mu.Unlock()
		return
	}
	if src == SourceSystem {
		m.snap.LiveSystemStart = tr.timeBase + tr.live.committer.phraseStart
		m.snap.LiveSystemEnd = tr.timeBase + tr.live.timeline
	}
	live := map[Source]string{} // a new map: snapshots handed out keep theirs
	for k, v := range m.snap.Live {
		if k != src {
			live[k] = v
		}
	}
	if text != "" {
		live[src] = text
	}
	m.snap.Live = live
	s := m.snap
	m.mu.Unlock()
	m.notify(s)
}

// commitSegment adds a line of tx (nil in tests) unless tx was replaced.
func (m *Manager) commitSegment(seg Segment, tx *trackTranscriber) {
	seg.Text = collapseLoops(seg.Text)
	if seg.Text == "" {
		return
	}
	if seg.ID == "" {
		seg.ID = core.NewID(m.cfg.Now())
	}
	m.mu.Lock()
	if tx != nil && !tx.currentLocked() {
		m.mu.Unlock()
		return
	}
	// The system track may not have committed this speech yet: its live text counts too.
	// Skip the echo check for merged lines: the system live text contains this line.
	merged := tx != nil && tx.mix != nil
	if seg.Source == SourceMic && !merged && isEcho(seg.Text, systemTextNear(m.snap.Segments, seg.Start, seg.End)+m.snap.Live[SourceSystem]) {
		m.mu.Unlock()
		m.noteMicText() // the microphone works; it heard the speakers
		return
	}
	if seg.Source == SourceSystem && seg.Speaker == "" && !m.snap.SpeakerFailed {
		seg.Speaker, _ = m.acoustic.labelFor(seg.Start, seg.End)
	}
	idx := m.segIdx
	m.segIdx++
	seg.StoreIdx = idx // before the snapshot's copy: translations find lines by it
	if m.snap.Segments == nil {
		m.snap.Segments = []Segment{}
	}
	m.snap.Segments = append(m.snap.Segments, seg)
	if len(m.snap.Segments) > maxSnapshotSegments {
		m.snap.Segments = m.snap.Segments[len(m.snap.Segments)-maxSnapshotSegments:]
	}
	seq := m.seq
	target := m.snap.Translate
	tr := m.translator
	s := m.snap
	mic := seg.Source == SourceMic
	m.mu.Unlock()
	if mic {
		m.noteMicText()
	} else {
		m.notify(s)
	}

	m.segWrites.Add(1)
	go func() {
		defer m.segWrites.Done()
		ctx := context.Background()
		_ = m.cfg.Store.AppendSegments(ctx, seq, []store.MeetingSegment{seg.Row()})
		// Audio classification can finish while the first insert is in
		// flight. Recheck after it so an earlier UPDATE cannot be lost.
		m.mu.Lock()
		labels := map[int]string{}
		if m.seq == seq {
			for _, current := range m.snap.Segments {
				if current.StoreIdx == seg.StoreIdx && current.confirmedSpeaker() != "" {
					labels[current.StoreIdx] = current.Speaker
				}
			}
		}
		m.mu.Unlock()
		m.writeSpeakerLabels(seq, labels)
		if tr != nil && strings.TrimSpace(target) != "" {
			tr.Enqueue([]Segment{seg})
		}
	}()
}

func (s Segment) confirmedSpeaker() string {
	if strings.HasPrefix(s.Speaker, "~") {
		return "" // A preview belongs to the snapshot, never the transcript.
	}
	return s.Speaker
}

// Row is the line as the store keeps it.
func (s Segment) Row() store.MeetingSegment {
	return store.MeetingSegment{
		Idx:     s.StoreIdx,
		Source:  toSegmentSource(s.Source),
		Speaker: s.confirmedSpeaker(),
		StartMS: s.Start.Milliseconds(),
		EndMS:   s.End.Milliseconds(),
		Text:    s.Text,
		Final:   s.Final,
	}
}

func toSegmentSource(s Source) store.SegmentSource {
	switch s {
	case SourceSystem:
		return store.SegmentSystem
	default:
		return store.SegmentMic
	}
}
