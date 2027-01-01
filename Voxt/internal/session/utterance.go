package session

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/dict"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// ErrOtherModel: the speech model is not the one that the caller asked for.
var ErrOtherModel = errors.New("session: another speech model is chosen")

// Utterance is the text of 16 kHz mono audio that another part of Voxt recorded,
// as a dictation would have it before any clean-up. The speech model has to be
// model, and gets words beside the dictionary's. It runs beside any session and
// leaves nothing in the history or the log.
func (m *Manager) Utterance(ctx context.Context, pcm []byte, model string, words []string) (string, error) {
	cfg := m.cfg
	r := &run{m: m, id: "sglive", req: StartRequest{Kind: store.KindTranscribe}, settings: cfg.Settings(), ctx: ctx, pcm: newPCMBuffer(), historyRetry: true}
	ready := cfg.ResolveASR(ctx, r.req.Kind, r.settings)
	switch {
	case ready.Err != nil:
		return "", ready.Err
	case ready.ASR == nil:
		return "", ErrNoASR
	case ready.ASRInfo.ID != model:
		return "", ErrOtherModel
	}
	r.svc = Services{ASR: ready.ASR, ASRInfo: ready.ASRInfo, VAD: ready.VAD}
	if r.settings.Dictionary.Enabled && cfg.Glossary != nil {
		r.terms, _ = cfg.Glossary(ctx) // none read: none used
	}
	r.settings.Audio.VAD.Off = true // SGLive found the speech; a dictation's check drops a short "stop"
	upload, _ := r.prepare(pcm)
	req := r.fileRequest(upload)
	req.Hints = slices.Concat(words, req.Hints)
	req.Utterance = true
	var res asr.Result
	var err error
	if ft, ok := ready.ASR.(asr.FileTranscriber); ok {
		res, err = ft.Transcribe(ctx, req)
	} else {
		res, err = asr.Recognize(ctx, ready.ASR, upload, req.Lang, req.Hints, req.Prompt, asr.Feed{})
	}
	if err != nil {
		return "", fmt.Errorf("speech model %s: %w", ready.ASRInfo.ID, err)
	}
	text := strings.TrimSpace(r.inScript(res.Text, res.Lang))
	if r.settings.Dictionary.Enabled {
		text = dict.Replace(text, r.terms) // not spoken: that can log the text
	}
	return text, nil
}
