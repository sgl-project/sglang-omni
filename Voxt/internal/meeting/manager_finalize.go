package meeting

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// ErrNoRecording means a finished meeting kept no recording to transcribe again.
var ErrNoRecording = errors.New("meeting: no recording kept")

func (m *Manager) releaseFinalPass(id string) {
	m.mu.Lock()
	m.endPassLocked(id)
	m.mu.Unlock()
}

// Reprocess reruns the final transcription pass unless it is already running.
func (m *Manager) Reprocess(ctx context.Context, id string) error {
	return m.reprocess(ctx, id, false, nil)
}

// reprocess is Reprocess with an import's extra progress callback. keepAudio
// delays ordinary retention until the import's correction and summary finish.
func (m *Manager) reprocess(ctx context.Context, id string, keepAudio bool, extraProgress func(float64)) error {
	m.mu.Lock()
	if _, running := m.finalizing[id]; running {
		m.mu.Unlock()
		return nil
	}
	if m.id == id && m.state.Active() {
		m.mu.Unlock()
		return ErrBusy
	}
	m.beginPassLocked(id)
	cfg := m.cfg
	m.mu.Unlock()
	defer m.releaseFinalPass(id)

	if keepAudio {
		privacy := cfg.Privacy
		cfg.Privacy = func() (out settings.Privacy) {
			out = privacy()
			out.KeepAudio = true
			return out
		}
	}
	mt, _, err := cfg.Store.Meeting(ctx, id)
	if err != nil {
		return err
	}
	switch mt.Status {
	case store.MeetingInterrupted, store.MeetingFinishing, store.MeetingDone:
	default:
		return fmt.Errorf("meeting: cannot reprocess %s", mt.Status)
	}
	if mt.Status == store.MeetingDone && mt.Audio == "" {
		return ErrNoRecording // its transcript stays as it is
	}
	retry := mt.Status != store.MeetingDone
	if mt.Mode == store.MeetingModeImport {
		settingsFn := cfg.Settings
		cfg.Settings = func() (out settings.Meeting) {
			out = settingsFn()
			out.NoFinalPass = false
			return out
		}
	}
	if retry { // the lines its failed pass had from the recording
		cfg.livePieces = m.piecesFor(id)
	}
	mt.Status = store.MeetingFinishing
	if err := cfg.Store.UpdateMeeting(ctx, mt); err != nil {
		return err
	}
	m.mu.Lock()
	current := m.id == id
	if current {
		m.snap.State = StateFinishing
		m.snap.Stage = StageTranscribing
		m.snap.Progress = 0
		m.snap.Since = cfg.Now()
	}
	s := m.snap
	m.mu.Unlock()
	m.notify(s) // an earlier meeting's page shows the pass too (Finishing)
	progress := m.finalizeProgress(id)
	if extraProgress != nil {
		finalProgress := progress
		progress = func(p float64) {
			finalProgress(p)
			extraProgress(p)
		}
	}
	err = FinalizePass(ctx, cfg, mt, progress)
	m.mu.Lock()
	current = m.id == id
	if current && err != nil {
		m.state, m.snap.State = StateInterrupted, StateInterrupted
	} else if current {
		m.resetAfterDone()
	}
	s = m.snap
	m.mu.Unlock()
	if current {
		m.notify(s)
	}
	if err != nil {
		return err
	}
	if retry {
		m.dropLivePieces(id)
	}
	if !keepAudio {
		m.compressLater(mt)
	}
	return nil
}

func (m *Manager) runFinalize(ctx context.Context, mt store.Meeting) {
	// The final pass holds what it uses; the recording hold would keep MTD's predecessor alive.
	m.mu.Lock()
	if m.releaseModels != nil {
		m.releaseModels()
		m.releaseModels = nil
	}
	m.mu.Unlock()
	auto := !m.cfg.Settings().NoAutoSummary
	if auto && m.overlapFor(mt.ID) == nil { // else armed while it recorded
		if o := m.startCorrectOverlap(mt.ID); o != nil {
			m.mu.Lock()
			if m.id == mt.ID || m.cfg.correctOverlap == nil {
				m.cfg.correctOverlap = o
			} else { // the next meeting records: its slot stays its own
				if m.ended == nil {
					m.ended = map[string]endedWork{}
				}
				e := m.ended[mt.ID]
				e.o = o
				m.ended[mt.ID] = e
			}
			m.mu.Unlock()
		}
	}
	m.mu.Lock()
	cfg := m.cfg
	// The manager may already be recording another meeting. FinalizePass
	// checks the stored labels of the meeting that actually ended.
	cfg.preserveLiveSpeakers = true
	m.mu.Unlock()
	cfg.livePieces, cfg.correctOverlap = m.piecesFor(mt.ID), m.overlapFor(mt.ID)
	cfg.keepLive = (cfg.LiveOnly != nil && cfg.LiveOnly()) || streamOnlyLive(ctx, cfg, mt)
	err := FinalizePass(ctx, cfg, mt, m.finalizeProgress(mt.ID))
	// A failed pass keeps the pieces: Continue processing takes their lines
	// again instead of recognising the whole track (Reprocess).
	// shortcut: they stay in memory until that rerun succeeds, text only;
	// drop them with the meeting if a session ever fails many.
	if err != nil {
		m.piecesFor(mt.ID).discard()
		m.dropCorrectOverlap(mt.ID)
	} else if !auto {
		m.dropLivePieces(mt.ID) // otherwise its windows wait for the summary
		m.dropCorrectOverlap(mt.ID)
	}
	m.mu.Lock()
	m.endPassLocked(mt.ID)
	if m.id != mt.ID {
		m.mu.Unlock()
		if err == nil {
			m.dropLivePieces(mt.ID) // no summary follows: nothing uses its work
		}
		m.dropCorrectOverlap(mt.ID)
		if err == nil {
			m.compressLater(mt) // done, though no longer the live meeting
		}
		return
	}
	if err != nil {
		m.state = StateInterrupted
		m.snap.State = StateInterrupted
		s := m.snap
		m.mu.Unlock()
		m.notify(s)
		return
	}
	meetingID := mt.ID
	m.state = StateDone
	m.snap.State = StateDone
	m.resetAfterDone()
	if auto {
		// Set with Done, so the view that Done rebuilds already sees it.
		if m.summarizing == nil {
			m.summarizing = map[string]time.Time{}
		}
		m.summarizing[meetingID] = m.cfg.Now()
	}
	s := m.snap
	m.mu.Unlock()
	m.notify(s)
	m.compressLater(mt) // once Done is shown; counted before the correction starts
	if auto {
		go m.correctAndSummarize(context.Background(), meetingID)
	}
}

// streamOnlyLive reports whether a meeting with live lines recorded tracks
// that all stream only (ta.File == nil, e.g. a realtime-only cloud model):
// the final pass has no file ASR to run on them, so it keeps the live
// transcript. Tracks without a recording keep their live lines either way.
// If a recorded track has file ASR or cannot be resolved, FinalizePass runs
// as usual and reports its real error.
func streamOnlyLive(ctx context.Context, cfg Config, mt store.Meeting) bool {
	if cfg.ASR == nil {
		return false
	}
	_, segs, err := cfg.Store.Meeting(ctx, mt.ID)
	if err != nil {
		return false
	}
	hasLive := false
	for _, s := range segs {
		if strings.TrimSpace(s.Text) != "" {
			hasLive = true
			break
		}
	}
	if !hasLive {
		return false
	}
	dir, anyRecording := filepath.Join(cfg.Dir, mt.Audio), false
	for _, src := range fromStoreMode(mt.Mode).Sources() {
		if _, ok := trackFile(dir, src); !ok {
			continue
		}
		anyRecording = true
		ta, err := cfg.ASR(ctx, src)
		if err != nil || ta.File != nil {
			return false
		}
	}
	return anyRecording
}

// dropCorrectOverlap cancels and clears the speculative correction, so a
// later correction asks the language model afresh (its context, like the
// dictionary, may have changed since).
func (m *Manager) dropCorrectOverlap(id string) {
	m.mu.Lock()
	var o *correctionOverlap
	if o = m.cfg.correctOverlap; o != nil && o.meeting == id {
		m.cfg.correctOverlap = nil
	} else if e, ok := m.ended[id]; ok {
		o, e.o = e.o, nil
		m.setEnded(id, e)
	}
	m.mu.Unlock()
	if o != nil && o.cancel != nil {
		o.cancel()
	}
}

// finalPass is a final pass that runs: when it began and how far it is (0 to 1).
type finalPass struct {
	since    time.Time
	progress float64
	done     chan struct{} // closed when it ends
}

func (m *Manager) beginPassLocked(id string) {
	m.finalizing[id] = finalPass{since: m.cfg.Now(), done: make(chan struct{})}
}

func (m *Manager) endPassLocked(id string) {
	if pass, running := m.finalizing[id]; running {
		close(pass.done)
		delete(m.finalizing, id)
	}
}

// Finishing reports whether meeting id's final pass runs, after the meeting
// ended or again from its page, since when and how far it is (0 to 1).
func (m *Manager) Finishing(id string) (since time.Time, progress float64, ok bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	p, ok := m.finalizing[id]
	return p.since, p.progress, ok
}

func (m *Manager) finalizeProgress(id string) func(float64) {
	return func(p float64) {
		m.mu.Lock()
		pass, running := m.finalizing[id]
		moved := running && int(p*100) != int(pass.progress*100)
		if running {
			pass.progress = p
			m.finalizing[id] = pass
		}
		if m.id == id {
			m.snap.Progress = p
		} else if !moved { // an earlier meeting's pass: its page redraws once per percent
			m.mu.Unlock()
			return
		}
		s := m.snap
		m.mu.Unlock()
		m.notify(s)
	}
}

// Summarizing reports whether the meeting that just ended is still having
// its transcript corrected and its summary written; it turns false, whether
// the summary came or failed, before Config.Updated runs. since: when it
// began.
func (m *Manager) Summarizing(id string) (since time.Time, ok bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	since, ok = m.summarizing[id]
	return since, ok
}

// correctAndSummarize corrects the transcript, then summarizes it; a
// correction that fails leaves the summary to the recognised text.
func (m *Manager) correctAndSummarize(ctx context.Context, id string) error {
	began := time.Now()
	var first error
	if err := m.CorrectTranscript(ctx, id); err != nil {
		first = err
		m.warn("correct: " + err.Error())
	}
	corrected := time.Since(began)
	live := m.overlapFor(id).takeSummary()
	m.dropCorrectOverlap(id)
	err := m.generateMeetingSummary(ctx, id, live)
	if live != nil {
		live.cancel()
	}
	if err != nil {
		first = errors.Join(first, err)
		m.warn("summary: " + err.Error())
	}
	if m.cfg.Log != nil {
		m.cfg.Log(fmt.Sprintf("meeting corrected in %v, summarised %v later", corrected.Round(time.Millisecond), (time.Since(began) - corrected).Round(time.Millisecond)))
	}
	m.dropLivePieces(id)
	m.mu.Lock()
	delete(m.summarizing, id) // before Updated, so its rebuild sees the end
	m.mu.Unlock()
	if m.cfg.Updated != nil {
		m.cfg.Updated(id)
	}
	return first
}

func (m *Manager) warn(msg string) {
	if m.cfg.Warn != nil {
		m.cfg.Warn(msg)
	}
}
