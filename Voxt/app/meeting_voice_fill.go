package main

import (
	"context"
	"errors"
	"strings"
	"time"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
)

// The permission for automatic matching covers the MOSS final pass.
// Ask separately before analyzing an already filed recording.
func fillVoiceConsent(parent *mygo.Window) mygo.MessageOptions {
	return mygo.MessageOptions{
		Parent: parent, Type: mygo.MessageWarning,
		Message:       i18n.T("Check this recording for missing speaker labels?"),
		Detail:        i18n.T("Voxt will compare remote voices on this device. You can review the suggestions before saving. The recording, transcript text, translations and existing labels stay unchanged."),
		CheckboxLabel: i18n.T("I have permission to process these voices."),
		Buttons:       []string{i18n.T("Cancel"), i18n.T("Check recording")},
		DefaultButton: 0, CancelButton: 0,
	}
}

func fillVoicePreview(parent *mygo.Window, suggestions []meeting.SpeakerSuggestion, offset, total int) mygo.MessageOptions {
	var lines []string
	for _, s := range suggestions {
		at := meeting.FormatPlaybackTime(time.Duration(s.StartMS) * time.Millisecond)
		lines = append(lines, at+"   "+i18n.T("Speaker %s", strings.TrimPrefix(s.Speaker, "s")))
	}
	action := i18n.T("Apply labels")
	if offset+len(suggestions) < total {
		action = i18n.T("Review next page")
	}
	if total > len(suggestions) {
		lines = append(lines, i18n.T("Suggestions %d–%d of %d", offset+1, offset+len(suggestions), total))
	}
	return mygo.MessageOptions{
		Parent: parent, Type: mygo.MessageWarning,
		Message:       i18n.T("Fill missing speaker labels (%d)?", total),
		Detail:        strings.Join(lines, "\n") + "\n\n" + i18n.T("Speaker numbers may be wrong. The existing summary will not be regenerated."),
		Buttons:       []string{i18n.T("Cancel"), action},
		DefaultButton: 0, CancelButton: 0,
	}
}

func shortVoicePreview(parent *mygo.Window, s meeting.SpeakerSuggestion) mygo.MessageOptions {
	at := meeting.FormatPlaybackTime(time.Duration(s.StartMS) * time.Millisecond)
	return mygo.MessageOptions{
		Parent: parent, Type: mygo.MessageWarning,
		Message:       i18n.T("Include this short line in the review?"),
		Detail:        at + "   " + i18n.T("Speaker %s", strings.TrimPrefix(s.Speaker, "s")) + "\n" + s.Excerpt + "\n\n" + i18n.T("Short lines can contain several voices. Skip this line if you are unsure."),
		Buttons:       []string{i18n.T("Cancel"), i18n.T("Skip this line"), i18n.T("Include this line")},
		DefaultButton: 1, CancelButton: 0,
	}
}

// The default skips the page. Users can still opt in to individual lines.
func reviewShortVoices(parent *mygo.Window, proposals []meeting.SpeakerSuggestion, ask func(mygo.MessageOptions) int) bool {
	var indices []int
	for i, p := range proposals {
		if p.Short {
			indices = append(indices, i)
		}
	}
	for len(indices) > 0 {
		page := indices[:min(8, len(indices))]
		indices = indices[len(page):]
		choice := 3
		if len(page) > 1 {
			var lines []string
			for _, i := range page {
				s := proposals[i]
				at := meeting.FormatPlaybackTime(time.Duration(s.StartMS) * time.Millisecond)
				lines = append(lines, at+"   "+i18n.T("Speaker %s", strings.TrimPrefix(s.Speaker, "s"))+"   "+s.Excerpt)
			}
			choice = ask(mygo.MessageOptions{
				Parent: parent, Type: mygo.MessageWarning,
				Message:       i18n.T("Include these short lines in the review?"),
				Detail:        strings.Join(lines, "\n") + "\n\n" + i18n.T("Short lines can contain several voices. Review individually if unsure."),
				Buttons:       []string{i18n.T("Cancel"), i18n.T("Skip page"), i18n.T("Include page"), i18n.T("Review individually")},
				DefaultButton: 1, CancelButton: 0,
			})
		}
		for _, i := range page {
			action := choice
			if choice == 3 {
				action = ask(shortVoicePreview(parent, proposals[i]))
			}
			if action != 1 && action != 2 {
				return false
			}
			proposals[i].Approved = action == 2
		}
	}
	return true
}

func (a *app) meetingFillSpeakers(id string) {
	d, manager, parent := a.mv.detail, a.meetMgr, a.win
	model := a.voiceModel.Load()
	if d == nil || d.id != id || manager == nil || model == nil || d.filling || d.correcting || !meeting.CanFillSpeakers(d.meeting, d.segments) {
		return
	}
	d.filling = true
	a.rebuildMeetingDetail()
	a.async(func() {
		n, err := 0, error(context.Canceled)
		if voicePermission(mygo.Dialog.Message(fillVoiceConsent(parent))) && a.voiceModel.Load() == model {
			// The encoder owns its deadline. A person reviewing the results has none.
			n, err = manager.FillSpeakers(context.Background(), id, func(proposals []meeting.SpeakerSuggestion) bool {
				ask := func(options mygo.MessageOptions) int {
					if a.voiceModel.Load() != model {
						return 0
					}
					choice, err := mygo.Dialog.Message(options)
					if err != nil {
						return 0
					}
					return choice.Button
				}
				if !reviewShortVoices(parent, proposals, ask) {
					return false
				}
				selected := make([]meeting.SpeakerSuggestion, 0, len(proposals))
				for _, proposal := range proposals {
					if !proposal.Short || proposal.Approved {
						selected = append(selected, proposal)
					}
				}
				if len(selected) == 0 {
					return false
				}
				proposals = selected
				const pageSize = 8
				for i := 0; i < len(proposals); i += pageSize {
					page := proposals[i:min(i+pageSize, len(proposals))]
					if ask(fillVoicePreview(parent, page, i, len(proposals))) != 1 {
						return false
					}
				}
				return true
			})
		}
		a.post(func() {
			if a.mv.detail == d {
				d.filling = false
				a.rebuildMeetingDetail()
			}
			switch {
			case errors.Is(err, context.Canceled):
				return
			case errors.Is(err, context.DeadlineExceeded):
				a.toast(i18n.T("Speaker matching timed out. No labels were saved."))
			case err != nil:
				a.toast(i18n.T("Speaker matching stopped. No labels were saved."))
			case n == 0:
				a.toast(i18n.T("No confident matches for missing speaker labels."))
			default:
				if current := a.mv.detail; current != nil && current.id == id {
					a.loadMeetingDetail(id)
				}
				a.toast(i18n.T("Speaker labels added: %d", n))
			}
		})
	})
}
