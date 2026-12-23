package meeting

// Filing a meeting that ended: at once, after the final pass, or once its
// question (history off, or started by mistake) is answered Keep.

import (
	"context"
	"fmt"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

func (m *Manager) endedMeeting(ended time.Time, elapsed time.Duration) store.Meeting {
	return store.Meeting{
		VoiceInputs: m.inputs.encoded(),
		Seq:         m.seq, ID: m.id, CreatedAt: m.snap.Started, EndedAt: ended,
		Status: store.MeetingDone, Mode: StoreMode(m.mode),
		DurationMS: elapsed.Milliseconds(), Audio: m.id, Speakers: speakerNamesJSON(m.snap.Speakers),
	}
}

// fileLocked files a meeting that ended: done at once, or after the final
// pass over its recording. It is called with mu held and lets go of it.
func (m *Manager) fileLocked(ctx context.Context, mt store.Meeting, elapsed time.Duration) error {
	m.snap.Elapsed = elapsed
	if m.cfg.Settings().NoFinalPass || m.cfg.ASR == nil {
		m.state = StateDone
		m.snap.State = StateDone
		meetingID := m.id
		auto := !m.cfg.Settings().NoAutoSummary
		m.mu.Unlock()
		if err := m.cfg.Store.UpdateMeeting(ctx, mt); err != nil {
			return err
		}
		m.mu.Lock()
		m.resetAfterDone()
		s := m.snap
		m.mu.Unlock()
		m.notify(s)
		if auto {
			go func() {
				_ = m.GenerateMeetingSummary(context.Background(), meetingID)
			}()
		}
		m.compressLater(mt)
		return nil
	}
	m.state = StateFinishing
	m.snap.State = StateFinishing
	m.snap.Stage = StageTranscribing
	m.snap.Progress = 0
	mt.Status = store.MeetingFinishing
	m.finalizing[mt.ID] = finalPass{since: m.cfg.Now()}
	m.mu.Unlock()
	if err := m.cfg.Store.UpdateMeeting(ctx, mt); err != nil {
		m.mu.Lock()
		delete(m.finalizing, mt.ID)
		if m.id == mt.ID {
			m.state, m.snap.State = StateInterrupted, StateInterrupted
		}
		m.mu.Unlock()
		m.notify(m.Current())
		return err
	}
	m.notify(m.Current())
	go m.runFinalize(context.Background(), mt)
	return nil
}

// Save keeps an asking-state meeting.
func (m *Manager) Save(ctx context.Context, id string) error {
	var saved *Snapshot
	defer func() { // once mu is free
		if saved != nil {
			m.notify(*saved)
		}
	}()
	m.mu.Lock()
	if err := m.requireID(id); err != nil {
		m.mu.Unlock()
		return err
	}
	if m.state != StateAsking {
		m.mu.Unlock()
		return fmt.Errorf("meeting: not asking")
	}
	elapsed := m.snap.Elapsed // as it ended (Finish): not the time spent answering
	mt := m.endedMeeting(m.cfg.Now(), elapsed)
	if m.snap.Mistake && m.cfg.Privacy().KeepHistory {
		// It asked only because little was heard: kept, it is filed as
		// any meeting that ended.
		m.snap.Mistake = false
		return m.fileLocked(ctx, mt, elapsed)
	}
	if err := m.cfg.Store.UpdateMeeting(ctx, mt); err != nil {
		m.mu.Unlock()
		return err
	}
	meetingID := m.id
	auto := !m.cfg.Settings().NoAutoSummary
	m.state = StateDone
	m.snap.State = StateDone
	m.resetAfterDone()
	s := m.snap
	saved = &s // the meeting no longer asks: its overlay goes
	m.mu.Unlock()
	if auto {
		go func() {
			_ = m.GenerateMeetingSummary(context.Background(), meetingID)
		}()
	}
	m.compressLater(mt)
	return nil
}
