package meeting

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// Manager owns at most one live meeting and writes its WAV archives.
type Manager struct {
	cfg Config

	modeMu sync.Mutex // one SetMode at a time: each starts and stops tracks from the mode it found
	// modeStarted runs when a mode change's new tracks have started, before
	// it takes mu again (nil but in tests, which pause or end the meeting
	// there).
	modeStarted func()

	voice    *voiceRun
	acoustic acousticSpeakers
	speakers speakerTracker
	mu       sync.Mutex
	id       string
	seq      int64
	mode     Mode
	state    State
	snap     Snapshot
	timeline *Timeline
	heard    time.Duration // the timeline's time at the last sound (Snapshot.Quiet)
	archive  *Archive
	mix      *mixer            // the merged stream's (TrackASR.Stereo), nil otherwise
	merged   *trackTranscriber // a Power-saving meeting's one stream for both tracks, until no track records
	// ownSpeakers: the meeting is on Power-saving's route (TrackASR.Stereo),
	// whose merged stream names the speakers; the live speaker model stays off.
	ownSpeakers bool
	// nextMode is the mode SetMode starts tracks for, until it switches to it.
	nextMode   Mode
	cancel     context.CancelFunc
	runCtx     context.Context
	tracks     map[Source]*track
	trackFails map[Source]int
	jobGen     int
	segIdx     int
	segWrites  sync.WaitGroup // segments on their way to the store
	// compressing are the kept recordings being compressed (compressLater).
	compressing  sync.WaitGroup
	translator   *LiveTranslator
	captions     chan captionJob
	captionLimit time.Duration
	captionStop  context.CancelFunc // the caption worker and its log
	plain        [2]string          // the transcript's translation (target, main) while captions show
	diag         captionDiag
	// speechLang is SetSpeechLang's language, once speechLangSet.
	speechLang    string
	speechLangSet bool
	// translateMain is SetTranslate's main ("" for a target the user picked).
	translateMain string
	subs          []func(Snapshot)
	releaseModels func()
	problems      problemState
	// A stored "finishing" row can also be left by a previous app session.
	finalizing map[string]finalPass // the final passes that run, by meeting
	// summarizing holds the meetings whose transcript is being corrected
	// and summarized after they ended (Summarizing).
	summarizing map[string]time.Time
	// ended holds the work a meeting did while it recorded once the next
	// meeting took cfg's livePieces and correctOverlap: its final pass,
	// correction and summary still use it (piecesFor, overlapFor).
	ended map[string]endedWork
}

// NewManager returns a meeting manager from cfg.
func NewManager(cfg Config) *Manager {
	if cfg.Now == nil {
		cfg.Now = time.Now
	}
	if cfg.FreeSpace == nil {
		cfg.FreeSpace = func(string) (int64, error) {
			return diskMinStartBytes * 2, nil
		}
	}
	if cfg.Settings == nil {
		cfg.Settings = func() settings.Meeting { return settings.Meeting{} }
	}
	if cfg.Privacy == nil {
		cfg.Privacy = func() settings.Privacy {
			return settings.Privacy{KeepHistory: true}
		}
	}
	if cfg.SystemCaptureOK == nil {
		cfg.SystemCaptureOK = func() bool { return cfg.System != nil }
	}
	m := &Manager{cfg: cfg, tracks: map[Source]*track{}, trackFails: map[Source]int{}}
	m.finalizing = make(map[string]finalPass)
	m.problems = newProblemState(cfg.Now)
	return m
}

// Start opens a meeting and begins capture on every track mode needs.
func (m *Manager) Start(ctx context.Context, req StartRequest) (string, error) {
	if req.Mode == "" {
		req.Mode = ModeMeeting
	}
	free, err := m.cfg.FreeSpace(m.cfg.Dir)
	if err != nil {
		return "", err
	}
	if free < diskMinStartBytes {
		return "", fmt.Errorf("meeting: not enough disk space")
	}
	m.mu.Lock()
	if m.state.Active() {
		m.mu.Unlock()
		return "", ErrBusy
	}
	// A timed-out track can outlive an interrupted meeting; it must not own the new archive or transcript.
	m.tracks = map[Source]*track{}
	m.mix, m.merged, m.ownSpeakers = nil, nil, false
	started := m.cfg.Now()
	id := core.NewID(started)
	m.id = id
	m.mode = req.Mode
	m.state = StateStarting
	m.jobGen = 0
	m.timeline = newTimeline(m.cfg.Now, started)
	m.snap = Snapshot{
		ID: id, Mode: req.Mode, State: StateStarting, Started: started,
		Levels: map[Source][]float64{},
		Live:   map[Source]string{},
	}
	m.segIdx = 0
	m.speakers = speakerTracker{}
	m.voice = nil
	m.acoustic = acousticSpeakers{}
	m.startCaptionState(req)
	// Made here so Finish can cancel a start that hangs.
	runCtx, cancel := context.WithCancel(context.Background())
	m.cancel = cancel
	rec := m.snap
	m.mu.Unlock()
	m.notify(rec)

	folder := id
	audioDir := filepath.Join(m.cfg.Dir, folder)
	created := false
	fail := func(err error) (string, error) {
		cancel()
		m.mu.Lock()
		m.stopVoiceLocked()
		m.mu.Unlock()
		if created {
			_ = m.cfg.Store.DeleteMeeting(ctx, id)
		}
		m.mu.Lock()
		archive := m.archive
		m.mu.Unlock()
		if archive != nil {
			_ = archive.Close()
		}
		_ = os.RemoveAll(audioDir)
		m.mu.Lock()
		m.resetIdle()
		s := m.snap
		m.mu.Unlock()
		m.notify(s)
		return "", err
	}
	if err := m.startCaptionWork(runCtx, req, id); err != nil {
		return fail(err)
	}
	if err := os.MkdirAll(audioDir, 0o755); err != nil {
		return fail(err)
	}
	mt := store.Meeting{
		ID: id, CreatedAt: started, Status: store.MeetingRecording,
		Mode: StoreMode(req.Mode), Audio: folder, Context: strings.TrimSpace(req.Context),
	}
	row, err := m.cfg.Store.CreateMeeting(ctx, mt)
	if err != nil {
		return fail(err)
	}
	created = true
	if runCtx.Err() != nil {
		return fail(runCtx.Err())
	}
	m.mu.Lock()
	m.seq = row.Seq
	m.archive = newArchive(audioDir)
	m.runCtx = runCtx
	m.trackFails = map[Source]int{}
	m.problems.reset()
	m.problems.noteHelperOld(!m.cfg.SystemCaptureOK())
	m.mu.Unlock()
	m.refreshProblem(nil)
	go m.watchDisk(runCtx)

	sources := req.Mode.Sources()
	if err := m.startTracks(runCtx, sources); err != nil {
		return fail(err)
	}
	m.mu.Lock()
	if runCtx.Err() != nil { // Finish came while the tracks started
		m.mu.Unlock()
		m.stopAllTracks()
		return fail(runCtx.Err())
	}
	m.state = StateRecording
	m.snap.State = StateRecording
	m.snap.Elapsed = m.timeline.Elapsed()
	if m.cfg.ModelHold != nil {
		m.releaseModels = m.cfg.ModelHold.Hold()
	}
	m.mu.Unlock()
	m.notify(m.Current())
	m.armWhileRecording(id, req.Mode)
	return id, nil
}

func (m *Manager) startTracks(ctx context.Context, sources []Source) error {
	for _, src := range sources {
		se := m.runTrack(ctx, src, m.audioFor(src))
		if se != nil {
			m.stopAllTracks()
			return se
		}
	}
	return nil
}

// Pause stops capture without ending the meeting.
func (m *Manager) Pause(_ context.Context, id string) error {
	m.mu.Lock()
	if err := m.requireID(id); err != nil {
		m.mu.Unlock()
		return err
	}
	if m.state != StateRecording {
		m.mu.Unlock()
		return fmt.Errorf("meeting: not recording")
	}
	// Dropped, not only stopped: a track whose stop timed out must not write
	// its audio from before the pause into the period Resume starts.
	m.dropTracksLocked(m.openSourcesLocked())
	m.timeline.NotePause()
	m.snap.LiveSpeakers = nil
	// A pause is not evidence that the system track stayed silent.
	m.problems.systemQuietSince = time.Time{}
	m.state = StatePaused
	m.snap.State = StatePaused
	m.snap.Elapsed = m.timeline.Elapsed()
	// Elapsed time omits the pause, so consecutive frames can be minutes apart.
	m.acoustic.pausedAt = m.snap.Elapsed
	paused := m.snap
	m.mu.Unlock()
	m.notify(paused) // it sent nothing: the overlay waited for another change
	return nil
}

// Resume restarts capture with new job ids.
func (m *Manager) Resume(ctx context.Context, id string) error {
	m.mu.Lock()
	if err := m.requireID(id); err != nil {
		m.mu.Unlock()
		return err
	}
	if m.state != StatePaused {
		m.mu.Unlock()
		return fmt.Errorf("meeting: not paused")
	}
	m.timeline.NoteResume()
	if m.archive != nil {
		// The tracks from before the pause have stopped: the files line up again here.
		if err := m.archive.NewPeriod(); err != nil && m.cfg.Warn != nil {
			m.cfg.Warn("meeting: aligning the recordings after a pause: " + err.Error())
		}
	}
	m.state = StateRecording
	m.snap.State = StateRecording
	sources := m.mode.Sources()
	runCtx := m.resumeContextLocked()
	m.mu.Unlock()
	if err := m.startTracks(runCtx, sources); err != nil {
		return err
	}
	m.mu.Lock()
	m.snap.Elapsed = m.timeline.Elapsed()
	m.mu.Unlock()
	m.notify(m.Current())
	return nil
}

// Finish ends capture and persists the meeting row.
func (m *Manager) Finish(ctx context.Context, id string) error {
	m.mu.Lock()
	if err := m.requireID(id); err != nil {
		m.mu.Unlock()
		return err
	}
	if !m.state.Active() {
		m.mu.Unlock()
		return fmt.Errorf("meeting: not active")
	}
	if m.state == StateFinishing || m.state == StateAsking {
		m.mu.Unlock()
		return nil // another End already owns the final pass or its Keep/Discard question
	}
	if m.state == StateStarting {
		// Start is still opening the tracks: it sees the cancel, then
		// stops them and drops the meeting, as nothing was recorded.
		m.cancel()
		m.mu.Unlock()
		return nil
	}
	keep := m.cfg.Privacy().KeepHistory
	// The tracks recognise what they still hold before they stop, a few
	// seconds: meanwhile the meeting shows as ending, not as recording.
	m.state = StateFinishing // claim End before notifying subscribers or stopping tracks without mu
	m.snap.State, m.snap.Stage, m.snap.Progress, m.snap.Since = StateFinishing, StageSaving, 0, m.cfg.Now()
	ending := m.snap
	m.mu.Unlock()
	m.notify(ending)
	m.mu.Lock()
	if m.id != id || !m.state.Active() { // discarded meanwhile
		m.mu.Unlock()
		return ErrNoMeeting
	}
	m.stopAllTracksLocked()
	if m.id != id || m.state != StateFinishing {
		m.mu.Unlock()
		return ErrNoMeeting
	}
	ended := m.cfg.Now()
	elapsed := m.timeline.Elapsed()
	// Allow one slow classifier request at End, without counting it as recording time.
	m.finishVoiceLocked(ctx, 10*time.Second)
	if m.id != id || m.state != StateFinishing {
		m.mu.Unlock()
		return ErrNoMeeting
	}
	if m.archive != nil {
		_ = m.archive.Close()
	}
	if m.cancel != nil {
		m.cancel()
	}
	mt := store.Meeting{
		Seq: m.seq, ID: m.id, CreatedAt: m.snap.Started, EndedAt: ended,
		Status: store.MeetingDone, Mode: StoreMode(m.mode),
		DurationMS: elapsed.Milliseconds(), Audio: m.id, Speakers: speakerNamesJSON(m.snap.Speakers),
	}
	mistake := m.cfg.ASR != nil && elapsed < MistakeWithin && heardWords(m.snap.Segments, m.snap.Live) < MistakeWords
	if !keep || mistake {
		m.state = StateAsking
		m.snap.State, m.snap.Stage = StateAsking, "" // no longer saving: it asks
		m.snap.Elapsed = elapsed                     // its length: the question's wait is not the meeting's
		m.snap.Mistake = mistake
		mt.Status = store.MeetingAsking
		m.mu.Unlock()
		_ = m.cfg.Store.UpdateMeeting(ctx, mt)
		m.notify(m.Current())
		return nil
	}
	return m.fileLocked(ctx, mt, elapsed)
}

// Discard drops the meeting and deletes its files. A recording in
// progress stops first: a capture left open would report into a meeting
// that is gone.
func (m *Manager) Discard(ctx context.Context, id string) error {
	m.mu.Lock()
	if err := m.requireID(id); err != nil {
		m.mu.Unlock()
		return err
	}
	if !m.state.Active() {
		m.mu.Unlock()
		return fmt.Errorf("meeting: not active")
	}
	if m.state == StateStarting {
		// As Finish: Start sees the cancel, stops its tracks and drops
		// the meeting.
		m.cancel()
		m.mu.Unlock()
		return nil
	}
	found := m.state
	m.stopAllTracksLocked() // lets go of mu while the tracks stop
	if m.id != id {         // ended meanwhile
		m.mu.Unlock()
		return ErrNoMeeting
	}
	if m.state != found {
		switch m.state {
		case StateRecording, StatePaused, StateAsking: // still the user's to cancel
		default:
			// End (or Save) came while the tracks stopped: its final pass
			// has the meeting now, which must not go under it.
			m.mu.Unlock()
			return fmt.Errorf("meeting: ended while it was being cancelled")
		}
	}
	m.dropWhileRecordingLocked()
	if m.archive != nil {
		_ = m.archive.Close() // an error here is of a file deleted next
	}
	if m.cancel != nil {
		m.cancel()
	}
	folder := filepath.Join(m.cfg.Dir, m.id)
	m.stopVoiceLocked()
	_ = m.cfg.Store.DeleteMeeting(ctx, m.id) // the meeting goes from memory either way: nothing could retry
	_ = os.RemoveAll(folder)                 // the same
	m.resetIdle()
	s := m.snap
	m.mu.Unlock()
	m.notify(s)
	return nil
}

// Current returns the latest snapshot.
func (m *Manager) Current() Snapshot {
	m.mu.Lock()
	defer m.mu.Unlock()
	s := m.snap
	if m.timeline != nil {
		s.Elapsed = m.timeline.Elapsed()
	}
	return s
}

// Subscribe calls fn whenever the snapshot changes.
func (m *Manager) Subscribe(fn func(Snapshot)) (cancel func()) {
	m.mu.Lock()
	m.subs = append(m.subs, fn)
	m.mu.Unlock()
	fn(m.Current())
	return func() {
		m.mu.Lock()
		defer m.mu.Unlock()
		for i, f := range m.subs {
			if fmt.Sprintf("%p", f) == fmt.Sprintf("%p", fn) {
				m.subs = append(m.subs[:i], m.subs[i+1:]...)
				return
			}
		}
	}
}

func (m *Manager) audioFor(src Source) session.Audio {
	switch src {
	case SourceMic:
		return m.cfg.Mic
	case SourceSystem:
		return m.cfg.System
	default:
		return nil
	}
}

func (m *Manager) nextJob(src Source) string {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.jobGen++
	return fmt.Sprintf("%s/%s/%d", m.id, src, m.jobGen)
}

// SetTranslate toggles live translation: target is the language ("" =
// off); main is the user's main language when target is Automatic, so a
// line already in target goes into main (LiveTranslator.Main).
func (m *Manager) SetTranslate(id, target, main string) error {
	m.mu.Lock()
	if err := m.requireID(id); err != nil {
		m.mu.Unlock()
		return err
	}
	if m.snap.Presenting && target == "" {
		m.mu.Unlock()
		return fmt.Errorf("meeting: presentation captions require a target language")
	}
	m.snap.Translate = target
	m.translateMain = main
	m.refreshTranslatorTarget()
	s := m.snap
	m.mu.Unlock()
	m.notify(s)
	return nil
}

func (m *Manager) requireID(id string) error {
	if m.id != id {
		return ErrNoMeeting
	}
	return nil
}

func (m *Manager) notify(s Snapshot) {
	m.mu.Lock()
	subs := append([]func(Snapshot){}, m.subs...)
	m.mu.Unlock()
	for _, fn := range subs {
		fn(s)
	}
}

func (m *Manager) resetIdle() {
	if m.releaseModels != nil {
		m.releaseModels()
		m.releaseModels = nil
	}
	m.problems.reset()
	m.id = ""
	m.seq = 0
	m.state = StateIdle
	m.snap = Snapshot{
		State:  StateIdle,
		Levels: map[Source][]float64{}, Live: map[Source]string{},
	}
	m.speakers = speakerTracker{}
	m.voice = nil
	m.acoustic = acousticSpeakers{}
	m.timeline = nil
	m.heard = 0
	m.archive = nil
	m.tracks = map[Source]*track{}
	m.trackFails = map[Source]int{}
	m.segIdx = 0
	m.translator = nil
	m.captions = nil
	m.captionLimit = 0
	m.runCtx = nil
}

func (m *Manager) resetAfterDone() {
	m.resetIdle()
}

func (m *Manager) stopAllTracks() {
	m.mu.Lock()
	m.stopAllTracksLocked()
	m.mu.Unlock()
}

func (m *Manager) stopAllTracksLocked() {
	m.stopTracksLocked(m.openSourcesLocked())
}

func (m *Manager) openSourcesLocked() []Source {
	sources := make([]Source, 0, len(m.tracks))
	for src := range m.tracks {
		sources = append(sources, src)
	}
	return sources
}

// stopTracksLocked stops the tracks of sources that are open. It lets go
// of mu while they stop.
func (m *Manager) stopTracksLocked(sources []Source) {
	pending := make([]*track, 0, len(sources))
	for _, src := range sources {
		if tr := m.tracks[src]; tr != nil {
			tr.stopping = true // read under mu when its Record returns
			pending = append(pending, tr)
		}
	}
	merged, end := m.endingMergedLocked(pending) // mix.go
	if len(pending) == 0 && merged == nil {
		return
	}
	// Live teardown updates the snapshot and must not run under Manager.mu (Finish holds it).
	m.mu.Unlock()
	// Each recognises the audio it still holds: together, the wait is the
	// longest one's, not their sum.
	var wg sync.WaitGroup
	for _, tr := range pending {
		wg.Go(tr.stop)
	}
	wg.Wait()
	endMerged(merged, end)
	m.segWrites.Wait() // the last words are in the store before the meeting ends
	m.mu.Lock()
}

// noteSpeech is a track's Silero hearing someone now (Snapshot.Quiet).
func (m *Manager) noteSpeech(src Source) {
	m.mu.Lock()
	m.diag.track(src).speech = m.cfg.Now()
	if m.timeline != nil {
		m.heard = m.timeline.Elapsed()
	}
	m.mu.Unlock()
}
