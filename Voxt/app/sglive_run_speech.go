package main

// What SGLive hears becomes text with the recognizer of dictation, so that only
// one speech model is loaded (docs/sglive.md).

import (
	"context"
	"errors"
	"fmt"
	"net/url"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
	"github.com/sgl-project/sglang-omni/Voxt/internal/providers"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

// sgliveRecognizer is the user's recognizer for dictation. cloud: what it hears
// leaves the Mac. ok: it can be used now.
func (a *app) sgliveRecognizer() (id, name string, cloud, ok bool) {
	m, ok := a.featureModel(local.ASR, hotkey.Transcribe)
	if id = m.ID; !ok {
		id = strings.TrimSpace(a.prefs.Features.Transcribe.ASR)
	}
	if _, remote := providers.LookupSpeech(id); remote {
		p, _ := a.setupOf(local.ASR, id)
		u, err := url.Parse(a.cloudRecognizerAddress(id))
		return id, setupName(local.ASR, p), err != nil || !core.IsLoopback(u.Hostname()), ok
	}
	if known, _ := models.Lookup(id); known.Runtime == models.Omni && a.runtimeKnown && !a.runtimeOK {
		ok = false
	}
	return id, uitext.ModelName(id), false, ok
}

// hearForSGLive answers the transcription address. The recognizer is the one of
// this moment, so another one on this Mac needs no new bar.
func (a *app) hearForSGLive(ctx context.Context, wav []byte, words string) (string, error) {
	pcm, rate, channels, err := asr.ReadWAV(wav)
	if err != nil || rate != asr.SampleRate || channels != 1 {
		return "", fmt.Errorf("not a 16 kHz mono recording (%d Hz, %d channels, %v)", rate, channels, err)
	}
	type pick struct {
		id      string
		manager *session.Manager
		err     error
	}
	picked := make(chan pick, 1)
	a.post(func() {
		id, _, _, ready := a.sgliveRecognizer()
		p := pick{id: id, manager: a.mgr}
		if _, hearing := a.sgliveAgreed(); !ready || a.mgr == nil {
			p.err = session.ErrNoASR
		} else if !hearing {
			p.err = errors.New("the user did not allow this speech service to hear SGLive's microphone")
			a.sgliveChanged()
		}
		picked <- p
	})
	select {
	case p := <-picked:
		if p.err != nil {
			return "", p.err
		}
		return p.manager.Utterance(ctx, pcm, p.id, strings.FieldsFunc(words, func(c rune) bool { return c == ',' || c == ' ' }))
	case <-ctx.Done():
		return "", ctx.Err()
	}
}

// polishForSGLive cleans up a spoken request as a dictation (docs/sglive.md).
func (a *app) polishForSGLive(ctx context.Context, words string) (string, error) {
	picked := make(chan *session.Manager, 1)
	a.post(func() { picked <- a.mgr })
	select {
	case manager := <-picked:
		if manager == nil {
			return "", session.ErrNoLLM
		}
		return manager.Polish(ctx, words)
	case <-ctx.Done():
		return "", ctx.Err()
	}
}
