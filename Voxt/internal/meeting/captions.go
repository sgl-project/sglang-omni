package meeting

import (
	"cmp"
	"context"
	"errors"
	"slices"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
)

var ErrCaptionModel = errors.New("meeting: presentation captions need a language model")

// Caption is a line said and its translation, separate from the recording's
// transcript. It shows as it was heard at once; its edit and Translation
// ("" until then) follow.
type Caption struct {
	ID          string `json:"-"`
	Text        string `json:"text"`
	Translation string `json:"translation"`
}

type captionJob struct {
	id, text, target string

	deadline time.Time
	input    speechInput
}

func (m *Manager) captionChat(ctx context.Context) (TranslationChat, error) {
	if m.cfg.LLM == nil {
		return nil, ErrCaptionModel
	}
	chat, err := m.cfg.LLM(ctx, m.cfg.Settings().LLM)
	if err != nil || chat == nil {
		return nil, errors.Join(ErrCaptionModel, err)
	}
	return chat, nil
}

func (m *Manager) startCaptions(ctx context.Context) error {
	chat, err := m.captionChat(ctx)
	if err != nil {
		return err
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	m.startCaptionsLocked(ctx, chat)
	return nil
}

func (m *Manager) startCaptionsLocked(ctx context.Context, chat TranslationChat) {
	settings := m.cfg.Settings()
	jobs := make(chan captionJob, maxTranslateScheduledBatch)
	ctx, stop := context.WithCancel(ctx)
	m.captions, m.captionStop = jobs, stop
	go m.logCaptionDiag(ctx, m.id)
	// Off in settings, captions still have 3 s phrases.
	m.captionLimit = time.Duration(cmp.Or(settings.PresentationSeconds, 3)) * time.Second
	go func() {
		for {
			select {
			case <-ctx.Done():
				return
			case job := <-jobs:
				job.input = m.speechInput
				var pair Caption
				var ok bool
				m.mu.Lock()
				for {
					if ctx.Err() != nil || m.captions != jobs {
						m.mu.Unlock()
						return
					}
					gen := m.captionGen
					job.target = m.snap.Translate
					if job.target != "" && m.translateMain != "" {
						job.target = compose.TranslateInto(job.target, m.translateMain, job.text, m.cfg.others()...)
					}
					m.mu.Unlock()
					pair, ok = job.render(ctx, chat)
					m.mu.Lock()
					if ctx.Err() != nil || m.captions != jobs {
						m.mu.Unlock()
						return
					}
					if gen == m.captionGen {
						break
					}
					// Retry in order, charging the old request to the same deadline.
					if !time.Now().Before(job.deadline) {
						ok = false
						break
					}
				}
				m.snap.CaptionMissed = !ok
				switch {
				case ok:
					m.diag.returned++
					m.diag.published++
					m.diag.lastPublished = m.cfg.Now()
				case !time.Now().Before(job.deadline):
					m.diag.timeouts++
				default: // an answer in time that was not a caption, or an error
					m.diag.returned++
					m.diag.failed++
				}
				if i := slices.IndexFunc(m.snap.Captions, func(c Caption) bool { return c.ID == pair.ID }); ok && i >= 0 {
					m.snap.Captions = slices.Clone(m.snap.Captions) // snapshots handed out keep theirs
					m.snap.Captions[i] = pair
				}
				s := m.snap
				m.mu.Unlock()
				m.notify(s)
			}
		}
	}()
}

// Queue under the commit lock: concurrent database writes can finish out of order.
func (m *Manager) queueCaption(seg Segment) {
	m.addCaption(Caption{ID: seg.ID, Text: strings.Join(strings.Fields(seg.Text), " ")})
	// Time spent waiting counts too: don't replay stale subtitles after an outage.
	job := captionJob{id: seg.ID, text: seg.Text, deadline: time.Now().Add(maximumLiveSegment)}
	select {
	case m.captions <- job:
		m.diag.queued++
	default:
		m.diag.dropped++
		m.snap.CaptionMissed = true
	}
}

func (m *Manager) addCaption(c Caption) {
	lines := append(slices.Clone(m.snap.Captions), c)
	m.snap.Captions = lines[max(0, len(lines)-maxSnapshotSegments):]
}

// captionLastLine opens captions with the last line said, not an empty
// strip: with its translation when the transcript has it. Called with m.mu
// held.
func (m *Manager) captionLastLine() {
	for _, seg := range slices.Backward(m.snap.Segments) {
		if strings.TrimSpace(seg.Text) == "" {
			continue
		}
		if seg.Translation != "" && m.snap.Translate != "" {
			m.addCaption(Caption{ID: seg.ID, Text: seg.Text, Translation: seg.Translation})
		} else {
			m.queueCaption(seg)
		}
		return
	}
}

func (j captionJob) render(parent context.Context, chat TranslationChat) (Caption, bool) {
	ctx, cancel := context.WithDeadline(parent, j.deadline)
	defer cancel()
	if ctx.Err() != nil {
		return Caption{}, false
	}
	c := Caption{ID: j.id, Text: j.text}
	in := j.input.build(ctx, compose.Transcribe, j.text, "")
	if in.Cleanup || in.Structure || in.TaskPrompt != "" || len(in.Glossary) > 0 || in.Dictionary != "" {
		text, ok := speechAnswer(ctx, chat, in, false)
		if ok && (j.target == "" || compose.Written(j.text, j.target) || !compose.Written(text, j.target)) {
			c.Text = strings.Join(strings.Fields(text), " ")
		}
	}
	if j.target == "" {
		return c, c.Text != ""
	}
	out, ok := speechAnswer(ctx, chat, j.input.build(ctx, compose.Translate, c.Text, j.target), false)
	if !ok {
		return c, false
	}
	c.Translation = strings.Join(strings.Fields(out), " ")
	return c, c.Text != "" && c.Translation != ""
}

// startCaptionState sets a new meeting's caption state from req: captions,
// or the live translator when req asks for none. Called with m.mu held.
func (m *Manager) startCaptionState(req StartRequest) {
	m.translateMain = req.CaptionMain
	m.translationCache = [2]string{req.CaptionTarget, req.CaptionMain}
	m.diag, m.speechLang, m.speechLangSet = captionDiag{}, "", false
	m.snap.Presenting = req.Mode == ModeCaptions || req.CaptionTarget != ""
	m.snap.Translate = req.CaptionTarget
	m.snap.AutomaticTarget = req.CaptionMain != ""
	if !m.snap.Presenting {
		m.initTranslator()
	}
}

// startCaptionWork starts meeting id's caption worker and its diagnostics
// log when req asks for captions.
func (m *Manager) startCaptionWork(ctx context.Context, req StartRequest, id string) error {
	if req.Mode != ModeCaptions && req.CaptionTarget == "" {
		return nil
	}
	return m.startCaptions(ctx)
}

func (m *Manager) currentCaptionLimit() time.Duration {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.captionLimit
}

// commitModeLocked publishes the capture mode and the corresponding view
// together. Translation follows the session across both views.
func (m *Manager) commitModeLocked(mode Mode, chat TranslationChat) {
	m.mode, m.snap.Mode = mode, mode
	presenting := mode == ModeCaptions
	if presenting != m.snap.Presenting {
		m.snap.Presenting = presenting
		m.snap.Captions, m.snap.CaptionMissed = nil, false
		m.captionGen++
		if presenting {
			m.translator = nil
			m.startCaptionsLocked(m.runCtx, chat)
			m.captionLastLine()
			return
		}
		m.captionStop()
		m.captions, m.captionLimit, m.speechLangSet = nil, 0, false
		m.initTranslator()
	}
	if mode == ModeRecording || mode == ModeSubtitles {
		m.snap.Translate, m.translateMain = "", ""
		m.snap.AutomaticTarget = false
	}
	if !presenting {
		m.refreshTranslatorTarget()
	}
}

// resumeContextLocked is the context Resume starts the tracks in. Pause
// stopped the tracks, not the caption worker: captions keep their context;
// an ordinary meeting gets a new one, as before captions.
func (m *Manager) resumeContextLocked() context.Context {
	if m.captions != nil {
		return m.runCtx
	}
	runCtx, cancel := context.WithCancel(context.Background())
	m.cancel = cancel
	m.runCtx = runCtx
	return runCtx
}

// CancelSubtitleStart cancels only the specified opening capture. Once it has
// started, the caller must stop it through the normal recording controls.
func (m *Manager) CancelSubtitleStart(id string) bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.id != id || m.state != StateStarting || m.mode != ModeSubtitles {
		return false
	}
	m.cancel()
	return true
}
