package main

import (
	"bytes"
	"context"
	"encoding/json"
	"slices"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

const askDraftKey = "ask-draft"

type askDraft struct {
	Text       string
	Segments   []boxTextSegment
	Images     [][]byte
	NextTextID int
}

// rememberAskDraft keeps only material that has not been sent.
func (a *app) rememberAskDraft() {
	if !a.box.open || a.boxSent() && !a.box.typedFollowUp {
		return
	}
	a.askDraft = askDraft{Text: a.box.text, Segments: slices.Clone(a.box.textSegments), Images: slices.Clone(a.box.images), NextTextID: a.box.nextTextID}
	// What the card took from the clipboard itself is not the user's draft.
	a.askDraft.Segments = slices.DeleteFunc(a.askDraft.Segments, func(s boxTextSegment) bool { return s.Copied })
	if clip := a.box.clip.image; len(clip) > 0 {
		a.askDraft.Images = slices.DeleteFunc(a.askDraft.Images, func(jpeg []byte) bool { return bytes.Equal(jpeg, clip) })
	}
	if a.boxSent() {
		a.askDraft.Images = nil
	}
	a.askDraft.Images = append(a.askDraft.Images, a.box.next.images...)
	a.askDraft.Images = a.askDraft.Images[:min(len(a.askDraft.Images), boxMaxImages)]
	if a.box.held != "" {
		// Note (Jiaxin Deng): as text, which the user can edit or take out; a
		// card that opens records, and its words would replace held.
		a.askDraft.Text = strings.TrimSpace(a.box.text + "\n" + a.box.held)
	}
	a.persistAskDraft()
}

func (a *app) restoreAskDraft() {
	draft := a.askDraft
	a.askDraft = askDraft{}
	a.box.text, a.box.textSegments, a.box.nextTextID = draft.Text, draft.Segments, draft.NextTextID
	a.box.textSegmentsDirty = true
	for _, jpeg := range draft.Images {
		bitmap, _ := decodeBoxBitmap(jpeg)
		a.box.images = append(a.box.images, jpeg)
		a.box.thumbs = append(a.box.thumbs, bitmap)
		a.box.imageInfo = append(a.box.imageInfo, boxImageCaption(bitmap, i18n.T("Pasted image")))
	}
	a.persistAskDraft()
}

func (a *app) persistAskDraft() {
	a.async(a.savingAskDraft())
}

func (a *app) savingAskDraft() func() {
	if a.lib == nil || a.lib.store == nil {
		return func() {}
	}
	draft := a.askDraft
	keep := a.prefs.Privacy.KeepHistory && (draft.Text != "" || len(draft.Segments) > 0 || len(draft.Images) > 0)
	revision := a.askDraftSeq.Add(1)
	documents := a.lib.store.Documents()
	return func() {
		a.askDraftWrite.Lock()
		defer a.askDraftWrite.Unlock()
		if revision != a.askDraftSeq.Load() {
			return
		}
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		if keep {
			data, err := json.Marshal(draft)
			if err == nil {
				_ = documents.Put(ctx, askDraftKey, data)
			}
		} else {
			_ = documents.Delete(ctx, askDraftKey)
		}
	}
}

func (a *app) loadAskDraft() {
	if !a.prefs.Privacy.KeepHistory {
		a.persistAskDraft()
		return
	}
	revision := a.askDraftSeq.Load()
	documents := a.lib.store.Documents()
	a.async(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		var draft askDraft
		data, ok, err := documents.Get(ctx, askDraftKey)
		if err != nil || !ok || json.Unmarshal(data, &draft) != nil {
			return
		}
		a.post(func() {
			if revision == a.askDraftSeq.Load() && a.prefs.Privacy.KeepHistory {
				a.askDraft = draft
			}
		})
	})
}
