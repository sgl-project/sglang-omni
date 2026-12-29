package main

// The socket of `Voxt transcribe` (transcribe_cli.go, internal/fileasr):
// open while the app runs, in the default data folder, 0600. It takes
// audio and gives back its text; it reads nothing of the user's.

import (
	"context"
	"errors"
	"fmt"
	"log"
	"path/filepath"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/fileasr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/historyapi"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/lang"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
)

type transcribeSocketState struct {
	transcribeStop context.CancelFunc
}

// openTranscribeSocket runs once, when the app is ready.
func (a *app) openTranscribeSocket() {
	ln, err := historyapi.Listen(filepath.Join(a.home(), fileasr.SocketName))
	if err != nil {
		log.Printf("transcribe socket: %v", err)
		return
	}
	ctx, cancel := context.WithCancel(context.Background())
	srv := &fileasr.Server{Open: a.fileRecognizer, OpenSpeakers: a.fileDiarizer, Done: a.logFileTranscription}
	go func() {
		if err := srv.Serve(ctx, ln); err != nil {
			log.Printf("transcribe socket: %v", err)
		}
	}()
	a.transcribeStop = cancel
}

// closeTranscribeSocket ends the transcriptions running and removes the
// socket, for quitting.
func (a *app) closeTranscribeSocket() {
	if a.transcribeStop != nil {
		a.transcribeStop()
	}
}

// fileRecognizer is Transcribe's speech model with the language hint of
// dictation, or lang when the command gives one.
func (a *app) fileRecognizer(ctx context.Context, languageTag string) (fileasr.Recognize, error) {
	id, languageTag, err := a.fileModel(ctx, languageTag)
	if err != nil {
		return nil, err
	}
	prov, _, err := a.local.ASR(ctx, id)
	if err != nil {
		return nil, err
	}
	return func(ctx context.Context, pcm []byte) (string, error) {
		res, err := asr.Recognize(ctx, prov, pcm, languageTag, nil, "", asr.Feed{})
		return lang.RenderChineseScript(res.Text, languageTag), err
	}, nil
}

// fileDiarizer is fileRecognizer for --speakers: Transcribe's speech
// model when it is MOSS-Transcribe-Diarize, the one model that tells
// speakers apart (as meetingDiarizer), and an error naming it otherwise.
func (a *app) fileDiarizer(ctx context.Context, languageTag string) (asr.Diarizer, asr.FileRequest, error) {
	id, languageTag, err := a.fileModel(ctx, languageTag)
	if err != nil {
		return nil, asr.FileRequest{}, err
	}
	needs := errors.New("--speakers needs MOSS-Transcribe-Diarize as Transcribe's speech model: choose it on Voxt's Speech models page")
	if id != models.ASRMoss {
		return nil, asr.FileRequest{}, needs
	}
	prov, opened, err := a.local.ASR(ctx, id)
	if err != nil {
		return nil, asr.FileRequest{}, err
	}
	d, ok := prov.(asr.Diarizer)
	if !ok || opened.ID != models.ASRMoss {
		return nil, asr.FileRequest{}, needs
	}
	return d, asr.FileRequest{Format: "pcm", SampleRate: asr.SampleRate, Lang: languageTag}, nil
}

// fileModel is the id of Transcribe's speech model and the language
// hint: languageTag, or dictation's when it is empty. It reads the
// settings on the main thread.
func (a *app) fileModel(ctx context.Context, languageTag string) (id, hint string, err error) {
	type pick struct {
		id, lang string
		ok       bool
	}
	ch := make(chan pick, 1)
	a.post(func() {
		m, ok := a.featureModel(local.ASR, hotkey.Transcribe)
		ch <- pick{m.ID, session.SpeechLang(a.prefs, i18n.Locale()), ok}
	})
	var p pick
	select {
	case p = <-ch:
	case <-ctx.Done():
		return "", "", ctx.Err()
	}
	if !p.ok {
		return "", "", errors.New("no speech model is installed for Transcribe: set one up on Voxt's Speech models page")
	}
	if languageTag == "" {
		languageTag = p.lang
	}
	return p.id, languageTag, nil
}

// logFileTranscription notes a `Voxt transcribe` in the logs, without
// its text.
func (a *app) logFileTranscription(segments int, audio time.Duration, err error) {
	e := core.LogEntry{Time: time.Now(), Level: core.SeverityInfo, Source: sessionSource,
		Message: fmt.Sprintf("transcribed a file for the command line: %s of audio, %d segments", audio.Round(time.Second), segments)}
	if err != nil {
		e.Level, e.Message = core.SeverityWarning, e.Message+": "+err.Error()
	}
	a.logs.Append(e)
}
