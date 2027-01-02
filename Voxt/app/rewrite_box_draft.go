package main

import (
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
	ImageInfo  []boxImageInfo // Images'
	Unread     []boxInput     // still being read when the card closed
	NextTextID int
}

// rememberAskDraft keeps what the composer holds: only material that has not
// been sent.
func (a *app) rememberAskDraft() {
	if !a.box.open {
		return
	}
	a.askDraft = askDraft{Text: a.box.text, Segments: slices.Clone(a.box.textSegments), Unread: a.boxUnread(), NextTextID: a.box.nextTextID}
	// What the card took from the clipboard itself is not the user's draft.
	a.askDraft.Segments = slices.DeleteFunc(a.askDraft.Segments, func(s boxTextSegment) bool { return s.Copied })
	a.askDraft.Unread = slices.DeleteFunc(a.askDraft.Unread, func(in boxInput) bool { return in.Copied })
	for i, info := range a.box.imageInfo {
		if !info.Copied {
			a.askDraft.Images, a.askDraft.ImageInfo = append(a.askDraft.Images, a.box.images[i]), append(a.askDraft.ImageInfo, info)
		}
	}
	if held := a.boxKeptSpeech(); held != "" {
		// Note (Jiaxin Deng): as text, which the user can edit or take out; a
		// card that opens records, and its words would replace held.
		a.askDraft.Text = strings.TrimSpace(a.box.text + "\n" + held)
	}
	a.persistAskDraft()
}

// restoreAskDraft puts the draft into the card that opens. It gives what is
// left to read.
func (a *app) restoreAskDraft() []boxInput {
	draft := a.askDraft
	a.askDraft = askDraft{}
	a.box.text, a.box.textSegments, a.box.nextTextID = draft.Text, draft.Segments, draft.NextTextID
	a.box.textSegmentsDirty = true
	for i, data := range draft.Images {
		info := boxImageInfo{Source: i18n.T("Pasted image")}
		if i < len(draft.ImageInfo) {
			info = draft.ImageInfo[i]
		}
		a.boxAddPicture(boxPicture{data: data, info: info})
		if info.File == 0 {
			a.boxRestoreThumb(data, info)
		}
	}
	a.persistAskDraft()
	return draft.Unread
}

// boxRestoreThumb draws a kept picture's thumbnail again, off the main thread:
// many of them would hold up the card as it opens.
func (a *app) boxRestoreThumb(data []byte, info boxImageInfo) {
	a.async(func() {
		picture, err := readBoxPicture(data, info.Source)
		if err != nil {
			return
		}
		a.post(func() {
			for _, p := range []boxPictures{a.box.pictures(), a.box.turn().pictures} {
				for i := range p.images {
					if len(p.images[i]) > 0 && &p.images[i][0] == &data[0] {
						p.thumbs[i], p.info[i].Width, p.info[i].Height = picture.thumb, picture.info.Width, picture.info.Height
						a.boxSync()
					}
				}
			}
		})
	})
}

func (a *app) persistAskDraft() {
	a.async(a.savingAskDraft())
}

func (a *app) savingAskDraft() func() {
	if a.lib == nil || a.lib.store == nil {
		return func() {}
	}
	draft := a.askDraft
	keep := a.prefs.Privacy.KeepHistory && (draft.Text != "" || len(draft.Segments) > 0 || len(draft.Images) > 0 || len(draft.Unread) > 0)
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

// unsentRewrite says this session's card holds input and nothing of it was
// ever sent: a new tab would leave the user with an empty field.
func (a *app) unsentRewrite() bool {
	n := a.slotIndex(a.slot)
	if n < 0 || a.slots[n].conv != "" || a.answer.open || a.boxSessionID() != "" {
		return false
	}
	if !a.box.open {
		d := a.askDraft
		return d.Text != "" || len(d.Segments) > 0 || len(d.Images) > 0
	}
	return a.box.text != "" || a.box.held != "" ||
		slices.ContainsFunc(a.box.textSegments, func(s boxTextSegment) bool { return !s.Copied }) ||
		slices.ContainsFunc(a.box.imageInfo, func(i boxImageInfo) bool { return !i.Copied })
}
