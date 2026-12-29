package meeting

// Importing a recording makes it an ordinary meeting: the existing final
// pass labels the single track with MTD, and the existing correction and
// summary use the user's meeting settings. A failed or cancelled import is
// interrupted with its WAV, so Continue processing can finish it later.

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// ImportRequest describes one recording picked by the user.
type ImportRequest struct {
	Name      string // the file's name, the meeting's title until the summary names it
	CreatedAt time.Time
	// Decode writes PCM16 mono at asr.SampleRate to wavPath. It may stream:
	// the import never holds a second copy of the whole recording for it.
	Decode func(ctx context.Context, wavPath string) error
}

// ErrNoHistory refuses an import that would otherwise have nowhere to be saved.
var ErrNoHistory = errors.New("meeting: Keep a history is off")

// ErrNoDiarizer means an import cannot label its speakers. Plain text is not
// a silent fallback for the speaker-labelled meeting the user asked for.
var ErrNoDiarizer = errors.New("meeting: MOSS-Transcribe-Diarize is not available")

// Import decodes req into a meeting and runs its ordinary final pass and
// correction/summary. It returns the meeting id even when processing stops,
// so the UI can open a meeting whose Continue processing finishes it.
func (m *Manager) Import(ctx context.Context, req ImportRequest, onProgress func(float64)) (string, error) {
	m.mu.Lock()
	if m.state.Active() || m.importing {
		m.mu.Unlock()
		return "", ErrBusy
	}
	m.importing = true
	m.mu.Unlock()
	defer func() {
		m.mu.Lock()
		m.importing = false
		m.mu.Unlock()
	}()
	if !m.cfg.Privacy().KeepHistory {
		return "", ErrNoHistory
	}
	free, err := m.cfg.FreeSpace(m.cfg.Dir)
	if err != nil {
		return "", err
	}
	if free < diskMinStartBytes {
		return "", fmt.Errorf("meeting: not enough disk space")
	}
	if req.Decode == nil {
		return "", fmt.Errorf("meeting: no recording decoder")
	}

	id := core.NewID(m.cfg.Now())
	audioDir := filepath.Join(m.cfg.Dir, id)
	if err := os.MkdirAll(audioDir, 0o755); err != nil {
		return "", err
	}
	created := false
	cleanup := func(first error) (string, error) {
		var removeDir, deleteRow error
		if created {
			deleteRow = m.cfg.Store.DeleteMeeting(context.WithoutCancel(ctx), id)
		}
		removeDir = os.RemoveAll(audioDir)
		return "", errors.Join(first, deleteRow, removeDir)
	}
	mt, err := m.cfg.Store.CreateMeeting(ctx, store.Meeting{
		ID: id, CreatedAt: req.CreatedAt, Status: store.MeetingFinishing,
		Mode: store.MeetingModeImport, Title: req.Name, Audio: id,
	})
	if err != nil {
		return cleanup(err)
	}
	created = true

	wavPath := filepath.Join(audioDir, string(SourceSystem)+".wav")
	decodeErr := req.Decode(ctx, wavPath)
	if decodeErr != nil {
		if ctx.Err() != nil || errors.Is(decodeErr, context.Canceled) || errors.Is(decodeErr, context.DeadlineExceeded) {
			fixErr := FixWAVHeader(wavPath) // a cancelled afconvert may not have closed its lengths
			markErr := m.markImportInterrupted(ctx, id)
			return id, errors.Join(decodeErr, fixErr, markErr)
		}
		return cleanup(decodeErr)
	}
	pcm, rate, err := readTrackPCM(m.cfg, wavPath)
	if err != nil || len(pcm) < 2 {
		if err == nil {
			err = fmt.Errorf("meeting: the recording contains no audio")
		}
		return cleanup(err)
	}
	duration := asr.Duration(pcm, rate)
	pcm = nil // the final pass reads the WAV itself; do not retain a second copy
	mt.EndedAt = mt.CreatedAt.Add(duration)
	mt.DurationMS = duration.Milliseconds()
	mt.Status = store.MeetingFinishing
	if err := m.cfg.Store.UpdateMeeting(ctx, mt); err != nil {
		return cleanup(err)
	}

	// A live speaker setting belongs to recorded meetings. An import has only
	// one mixed track and explicitly asked for speakers, so its final pass
	// requires MTD even when that live setting is off. NoFinalPass is likewise
	// the recorded-meeting shortcut, not a way to skip an import's only pass.
	importCfg := m.importSettings(m.cfg)
	if err := m.reprocess(ctx, id, importCfg, true, onProgress); err != nil {
		markErr := m.markImportInterrupted(ctx, id)
		return id, errors.Join(err, markErr)
	}
	if !m.cfg.Settings().NoAutoSummary {
		err := m.correctAndSummarize(ctx, id)
		if err != nil && (ctx.Err() != nil || errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded)) {
			markErr := m.markImportInterrupted(ctx, id)
			return id, errors.Join(err, markErr)
		}
		// Other model errors are warnings, exactly as after a recorded meeting:
		// the imported transcript is still useful and the summary can be written
		// or corrected from the ordinary meeting page.
	}
	if ctx.Err() != nil {
		markErr := m.markImportInterrupted(ctx, id)
		return id, errors.Join(ctx.Err(), markErr)
	}
	current, _, err := m.cfg.Store.Meeting(context.WithoutCancel(ctx), id)
	if err != nil {
		return id, err
	}
	if err := applyAudioRetention(context.WithoutCancel(ctx), m.cfg, current, ModeImport); err != nil {
		return id, err
	}
	current, _, err = m.cfg.Store.Meeting(context.WithoutCancel(ctx), id)
	if err == nil {
		m.compressLater(current)
	}
	return id, err
}

func (m *Manager) importSettings(cfg Config) Config {
	settingsFn := cfg.Settings
	cfg.Settings = func() (out settings.Meeting) {
		out = settingsFn()
		out.Speakers = true
		out.NoFinalPass = false
		return out
	}
	return cfg
}

func (m *Manager) markImportInterrupted(ctx context.Context, id string) error {
	current, _, err := m.cfg.Store.Meeting(context.WithoutCancel(ctx), id)
	if err != nil {
		return err
	}
	if current.Status == store.MeetingInterrupted || current.Status == store.MeetingDone && current.Audio == "" {
		return nil
	}
	current.Status = store.MeetingInterrupted
	if current.AudioUntil.IsZero() {
		current.AudioUntil = retryAudioUntil(m.cfg, current)
	}
	return m.cfg.Store.UpdateMeeting(context.WithoutCancel(ctx), current)
}
