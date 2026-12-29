package meeting

import (
	"context"
	"fmt"
	"maps"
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
	// Spoken writes a recognised line as dictation's transcript has it:
	// the dictionary's aliases replaced by their terms (dict.Replace), on
	// the live path and the final pass alike. nil: as recognised.
	Spoken func(text string) string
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
	script   string              // TrackASR.Script
	spoken   func(string) string // TrackASR.Spoken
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
	m.mu.Lock()
	id := m.id
	m.mu.Unlock()
	ta = ta.withContext(m.cfg.ownContext(ctx, id))
	if ta.Stereo != nil {
		return nil, m.openMerged(ctx, ta, owner)
	}
	return m.openTranscriber(ctx, ta, src, job, owner, false)
}

// openTranscriber makes src's transcriber, or with merged the meeting's
// merged stream (TrackASR.Stereo).
func (m *Manager) openTranscriber(ctx context.Context, ta TrackASR, src Source, job string, owner *track, merged bool) (*trackTranscriber, error) {
	tr := &trackTranscriber{mgr: m, src: src, job: job, script: ta.Script, spoken: ta.Spoken, owner: owner}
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
	m.mu.Lock()
	limit := m.captionLimit
	m.mu.Unlock()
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
			committer:    Committer{captionLimit: limit},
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
		// Captions turn on and off mid-meeting; until they do, the stream
		// works as an ordinary meeting's (spokenLang keeps its language).
		live.LimitNow = m.currentCaptionLimit
		live.LangNow = func() string { return m.spokenLang(ta.StreamReq.Lang) }
		live.OnOpen = func(lang string) {
			if m.currentCaptionLimit() > 0 {
				m.noteTrackLang(src, lang)
			}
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
		tr.cutter.captionLimit = limit
		tr.cutter.SetModel(vadStream)
		tr.file = scriptedFile{ta.File, ta.Script, ta.Spoken}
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
			tr.mgr.noteSpeech(tr.src)
		}
		tr.updateLive(spokenAs(inScript(tr.live.LiveText(), "", tr.script), tr.spoken))
		return nil
	}
	tr.cutter.captionLimit = tr.mgr.currentCaptionLimit()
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
		defer tr.closeMix()() // mix.go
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
	tr.mgr.commitSegment(tr.place(seg), tr.owner)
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
	tr.mgr.addPiece(seg, tr.owner)
}

// place puts a line of the stream on the meeting's timeline, in its
// script and with the dictionary's terms.
func (tr *trackTranscriber) place(seg Segment) Segment {
	seg.Text = spokenAs(inScript(seg.Text, "", tr.script), tr.spoken)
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
	req.Lang = tr.mgr.spokenLang(req.Lang)
	req.Audio = u.PCM
	res, err := tr.file.Transcribe(ctx, req)
	if err != nil {
		tr.mgr.noteTrackError(tr.src, err)
		return
	}
	text := sanitizeSegmentText(res.Text, req, true)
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
	tr.mgr.commitSegment(seg, tr.owner)
}

func (tr *trackTranscriber) updateLive(text string) {
	m, src := tr.mgr, tr.src
	m.mu.Lock()
	if tr.owner != nil && m.tracks[src] != tr.owner {
		m.mu.Unlock()
		return
	}
	if src == SourceSystem {
		m.snap.LiveSystemStart = tr.timeBase + tr.live.committer.start()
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
		if text != m.snap.Live[src] {
			m.diag.track(src).partial = m.cfg.Now()
		}
	}
	m.snap.Live = live
	s := m.snap
	m.mu.Unlock()
	m.notify(s)
}

func (m *Manager) commitSegment(seg Segment, expected *track) {
	seg.Text = collapseLoops(seg.Text)
	if seg.Text == "" {
		return
	}
	if seg.ID == "" {
		seg.ID = core.NewID(m.cfg.Now())
	}
	m.mu.Lock()
	if expected != nil && m.tracks[seg.Source] != expected {
		m.mu.Unlock()
		return
	}
	// The system track may not have committed this speech yet: its live text counts too.
	// Skip the echo check for merged lines: the system live text contains this line.
	if seg.Source == SourceMic && m.merged == nil && isEcho(seg.Text, systemTextNear(m.snap.Segments, seg.Start, seg.End)+m.snap.Live[SourceSystem]) {
		m.mu.Unlock()
		m.noteMicText() // the microphone works; it heard the speakers
		return
	}
	if seg.Source == SourceSystem && seg.Speaker == "" && !m.snap.SpeakerFailed {
		seg.Speaker, _ = m.acoustic.labelFor(seg.Start, seg.End)
	}
	// Retire only this track's stale preview. Cloning keeps earlier snapshots unchanged.
	if m.snap.Live[seg.Source] != "" {
		live := maps.Clone(m.snap.Live)
		delete(live, seg.Source)
		m.snap.Live = live
	}
	idx := m.segIdx
	m.segIdx++
	seg.StoreIdx = idx // before the snapshot's copy: translations find lines by it
	if m.snap.Segments == nil {
		m.snap.Segments = []Segment{}
	}
	m.snap.Segments = append(m.snap.Segments, seg)
	m.diag.track(seg.Source).commit = m.cfg.Now()
	if len(m.snap.Segments) > maxSnapshotSegments {
		m.snap.Segments = m.snap.Segments[len(m.snap.Segments)-maxSnapshotSegments:]
	}
	seq := m.seq
	tr := m.translator
	var generation uint64
	if tr != nil && strings.TrimSpace(m.snap.Translate) != "" {
		generation = tr.Gen()
	} else {
		tr = nil
	}
	if m.captions != nil {
		m.queueCaption(seg)
	}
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
		// A target change during the insert already backfilled this line.
		// A switch-off or a new meeting must not restart the old request.
		if tr != nil && m.seq == seq && m.translator == tr && tr.Gen() == generation {
			tr.Enqueue([]Segment{seg})
		}
		m.mu.Unlock()
		m.writeSpeakerLabels(seq, labels)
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
