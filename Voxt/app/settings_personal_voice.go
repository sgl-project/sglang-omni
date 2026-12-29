package main

import (
	"context"
	"encoding/binary"
	"errors"
	"io"
	"sync/atomic"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/macx"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
)

type personalVoiceState struct {
	personalVoice      atomic.Pointer[meeting.PersonalVoice]
	personalSetup      bool
	personalGeneration uint64
}

func (a *app) personalVoiceFilter() session.VoiceFilter {
	if v := a.personalVoice.Load(); v != nil {
		return v.Matches
	}
	return nil
}

func personalConsent(parent *mygo.Window) mygo.MessageOptions {
	return mygo.MessageOptions{
		Parent: parent, Type: mygo.MessageWarning,
		Message:       i18n.T("Filter dictation and voice tasks by your voice until you quit?"),
		Detail:        i18n.T("Choose the local CAM++ model and a recording of yourself. Voxt compares microphone clips on this device. Voiceprints can be biometric data. Get permission from anyone whose voice may be processed. Voxt never saves or uploads voiceprints. A matching clip can still include other voices and goes to your selected speech model."),
		CheckboxLabel: i18n.T("This is my voice and I have permission to process these voices."),
		Buttons:       []string{i18n.T("Cancel"), i18n.T("Choose CAM++ model…")},
		CancelButton:  0, DefaultButton: 0,
	}
}

// Enrollment uses a recording the user chooses, never a meeting track or
// an implicit sample from the next dictation.
func (a *app) setPersonalVoice(enabled bool) {
	if !enabled {
		a.personalGeneration++
		a.personalSetup = false
		if v := a.personalVoice.Swap(nil); v != nil {
			v.Revoke()
		}
		return
	}
	if a.personalSetup || a.personalVoice.Load() != nil {
		return
	}
	a.personalSetup = true
	a.personalGeneration++
	generation := a.personalGeneration
	consent := personalConsent(a.win)
	picker := voiceModelPicker(a.win)
	sample := mygo.OpenDialogOptions{
		Parent: a.win, Title: i18n.T("Choose 3–12 seconds of your voice alone"),
		Message: i18n.T("Choose a clear WAV or M4A recording without music or other voices."),
		Filters: []mygo.FileFilter{{Name: "WAV, M4A", Extensions: []string{"wav", "m4a"}}},
	}
	a.async(func() {
		var voice *meeting.PersonalVoice
		var problem string
		defer func() {
			a.post(func() {
				if generation != a.personalGeneration {
					if voice != nil {
						voice.Revoke()
					}
					return
				}
				a.personalSetup = false
				if problem != "" {
					a.toast(problem)
					return
				}
				if voice != nil {
					a.personalVoice.Store(voice)
				}
			})
		}()
		if !voicePermission(mygo.Dialog.Message(consent)) {
			return
		}
		model, err := chooseVoiceModel(picker, false)
		if err != nil {
			problem = i18n.T("Check the local CAM++ model and encoder. Voice filtering is off.")
			return
		}
		if model == nil {
			return
		}
		defer func() {
			if voice == nil {
				model.Revoke()
			}
		}()
		files, err := mygo.Dialog.Open(sample)
		if err == nil && len(files) == 0 {
			return
		}
		if err == nil && len(files) == 1 {
			if pcm, readErr := readVoiceSample(files[0]); readErr == nil {
				voice, err = model.PersonalVoice(context.Background(), pcm)
				clear(pcm)
			}
		}
		if voice == nil || err != nil {
			problem = i18n.T("Could not check this sample. Choose 3–12 seconds of clear speech from one person.")
		}
	})
}

// Bound the actual decode independently of the file's reported duration.
// No temporary file or sample path is kept by Voxt.
func readVoiceSample(path string) ([]byte, error) {
	f, err := macx.OpenAudioFile(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	rate := f.SampleRate()
	invalid := errors.New("invalid voice sample duration or rate")
	if rate < 8000 || rate > 192000 {
		return nil, invalid
	}
	var raw []byte
	samples := make([]float32, 4096)
	for {
		n, err := f.Read(samples)
		if len(raw)+2*n > 12*rate*2 {
			return nil, invalid
		}
		for _, sample := range samples[:n] {
			raw = binary.LittleEndian.AppendUint16(raw, uint16(int16(sample*32768)))
		}
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return nil, err
		}
	}
	if len(raw) < 3*rate*2 {
		return nil, invalid
	}
	return pcm16Mono(asr.SampleRate, raw, rate, 1), nil
}
