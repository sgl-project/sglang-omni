package main

// A degraded Transcribe result can be cleaned up again from its answer card.
// The retry runs only Manager.Polish: no ASR, recording, or insertion.

import (
	"context"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

type polishRetry struct {
	id      string
	message string // the card warning to restore if the retry fails
	cancel  context.CancelFunc
}

func (a *app) retryPolish() {
	if !a.answer.open && a.sess.CanRetryPolish() {
		a.openAnswer(a.sess) // the notice's Polish again opens the existing card
	}
	card := a.answer
	if a.mgr == nil || !card.open || card.kind != store.KindTranscribe || card.id != a.sess.ID ||
		card.polishing || card.polishResolved || !a.sess.CanRetryPolish() {
		return
	}
	ctx, cancel := context.WithCancel(context.Background())
	a.polishRetry = polishRetry{id: card.id, message: card.msg, cancel: cancel}
	a.answer.polishing, a.answer.msg = true, ""
	a.answer.copied = false
	a.answer.copySeq++
	a.overlaySync()
	manager, id, text := a.mgr, card.id, a.sess.Spoken
	a.async(func() {
		polished, err := manager.Polish(ctx, text)
		a.post(func() { a.finishPolishRetry(id, polished, err) })
	})
}

func (a *app) finishPolishRetry(id, polished string, err error) {
	retry := a.polishRetry
	if retry.id != id {
		return
	}
	if retry.cancel != nil {
		retry.cancel()
	}
	a.polishRetry = polishRetry{}
	if !a.answer.open || a.answer.id != id {
		return
	}
	a.answer.polishing = false
	if err != nil {
		a.answer.msg = retry.message // the recognised text and its warning stay
		a.overlaySync()
		return
	}
	if a.sess.ID != id || a.sess.State.Live() {
		return // a new dictation superseded this retry
	}
	a.answer.text, a.answer.highlights = polished, nil
	a.answer.polishResolved, a.answer.msg = true, ""
	a.answer.copied = false
	a.answer.copySeq++
	a.savePolishedResult(id, polished)
	a.overlaySync()
}

func (a *app) cancelPolishRetry() {
	retry := a.polishRetry
	if retry.cancel != nil {
		retry.cancel()
	}
	a.polishRetry = polishRetry{}
	if retry.id != "" && a.answer.open && a.answer.id == retry.id {
		a.answer.polishing = false
	}
}

// savePolishedResult updates only an existing history entry. History being off
// or the entry having been deleted means there is nothing to update.
func (a *app) savePolishedResult(id, polished string) {
	if a.lib == nil || !a.prefs.Privacy.KeepHistory {
		return
	}
	history := a.lib.store.History()
	a.async(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		entry, err := history.Get(ctx, id)
		if err != nil {
			return // disabled history or an entry the user deleted: add none
		}
		entry.Result, entry.Error = polished, ""
		if err := history.Put(ctx, entry); err != nil {
			a.post(func() {
				a.logs.Append(core.LogEntry{Time: time.Now(), Level: core.SeverityWarning, Source: sessionSource, Message: "polish retry history: " + err.Error()})
			})
			return
		}
		a.post(a.historyChanged)
	})
}
