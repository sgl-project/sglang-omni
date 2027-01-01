package main

import (
	"context"
	"errors"
	"fmt"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/dictation"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

type meetingDiarizerFake struct{ fakeTranscriptions }

func (f *meetingDiarizerFake) Diarize(context.Context, asr.FileRequest) (asr.Result, error) {
	return asr.Result{}, nil
}

type meetingMTDLocal struct {
	local.NotInstalled
	provider asr.Provider
}

func (l *meetingMTDLocal) Installed(kind local.Kind) []local.Model {
	if kind == local.ASR {
		return []local.Model{{Kind: local.ASR, ID: models.ASRMoss}}
	}
	return nil
}

func (l *meetingMTDLocal) ASR(_ context.Context, id string) (asr.Provider, local.Model, error) {
	if id != models.ASRMoss {
		return nil, local.Model{}, local.NotInstalledError(local.ASR, id)
	}
	return l.provider, local.Model{Kind: local.ASR, ID: models.ASRMoss}, nil
}

func TestMeetingDiarizerRequiresInstalledMTD(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.local = &fakeLocal{ASRP: &fakeTranscriptions{}}
	d, err := a.meetingDiarizer(context.Background())
	if err != nil || d != nil {
		t.Fatalf("without MTD: diarizer %v, err %v", d, err)
	}
	provider := &meetingDiarizerFake{}
	a.local = &meetingMTDLocal{provider: provider}
	a.prefs.General.MainLanguage = "en" // an unknown language keeps the selected model
	a.prefs.Features.Meeting.Speakers = true
	d, err = a.meetingDiarizer(context.Background())
	if err != nil || d != provider {
		t.Fatalf("with MTD: diarizer %v, err %v", d, err)
	}
}

// Speaker labels are off by default: with MTD installed a meeting neither
// diarizes nor opens MTD on Automatic while another model knows the
// language, so both tracks are recognised while it records. In the
// weekly-meeting benchmark MTD made the summary wait about a minute
// longer and got 14% of the words wrong against 8%.
func TestMeetingSpeakerLabelsOffByDefault(t *testing.T) {
	for _, on := range []bool{false, true} {
		t.Run(fmt.Sprintf("speakers %t", on), func(t *testing.T) {
			a, _, _ := newTestApp(t)
			a.prefs.General.MainLanguage = "zh"
			a.prefs.Features.Meeting.Speakers = on
			a.local = &meetingMTDLocal{provider: &meetingDiarizerFake{}}
			if d, err := a.meetingDiarizer(context.Background()); err != nil || (d != nil) != on {
				t.Errorf("diarizer %v, err %v; want one %t", d, err, on)
			}
			l := &meetingGateLocal{}
			a.local = l
			if _, err := a.meetingTrackASR(context.Background(), meeting.SourceSystem); err != nil {
				t.Fatal(err)
			}
			want := models.ASRAccurate
			if on {
				want = models.ASRMoss
			}
			if l.opened != want {
				t.Errorf("Automatic opened %s, want %s", l.opened, want)
			}
		})
	}
	t.Run("MTD alone still opens", func(t *testing.T) {
		a, _, _ := newTestApp(t)
		a.prefs.General.MainLanguage = "zh"
		l := &meetingMTDLocal{provider: &meetingDiarizerFake{}}
		a.local = l
		if _, err := a.meetingTrackASR(context.Background(), meeting.SourceSystem); err != nil {
			t.Fatalf("the one installed model: %v", err)
		}
	})
}

// A meeting gives its speech model the language hint dictation gives it
// (the main language, which says Simplified or Traditional Chinese), on
// the live path and the final pass alike (#3387).
func TestMeetingTrackASRUsesDictationLanguage(t *testing.T) {
	for _, tc := range []struct{ main, want string }{
		{"zh-Hant", "zh-Hant"},
		{"zh-Hans", "zh-Hans"},
		{"", ""}, // English UI, no main language: no hint (#3398)
	} {
		a, _, _ := newTestApp(t)
		a.local = &fakeLocal{ASRP: &fakeTranscriptions{}}
		a.prefs.General.MainLanguage = tc.main
		ta, err := a.meetingTrackASR(context.Background(), meeting.SourceMic)
		if err != nil {
			t.Fatal(err)
		}
		if ta.Lang != tc.want || ta.StreamReq.Lang != tc.want {
			t.Errorf("main %q: file Lang %q, stream Lang %q; want %q", tc.main, ta.Lang, ta.StreamReq.Lang, tc.want)
		}
	}
}

// A meeting gives its speech model the dictionary terms and the speech
// context dictation gives it, on the live path and the final pass alike;
// with the dictionary or its speech-model hints off it gives no terms
// (#3988).
func TestMeetingTrackASRUsesDictionary(t *testing.T) {
	for _, tc := range []struct {
		name          string
		dict, asrHint bool
		want          []string
	}{
		{"on", true, true, []string{"Voxt", "Typeless", "SGLang"}},
		{"dictionary off", false, true, nil},
		{"hints off", true, false, nil},
	} {
		a, _, _ := newTestApp(t)
		a.local = &fakeLocal{ASRP: &fakeTranscriptions{}}
		a.prefs.Dictionary.Enabled, a.prefs.Dictionary.ASRHints = tc.dict, tc.asrHint
		a.prefs.Dictionary.SpeechContext = "A Zoom call about Voxt"
		now := time.Now()
		for _, tm := range []store.Term{
			{ID: "1", Term: "Typeless", Enabled: true, UpdatedAt: now},
			{ID: "2", Term: "Voxt", Enabled: true, UpdatedAt: now.Add(time.Second)},
			{ID: "3", Term: "Disabled", Enabled: false, UpdatedAt: now},
			{ID: "4", Term: "SGLang", Aliases: []string{"S G lang"}, Enabled: true, UpdatedAt: now.Add(-time.Second)},
		} {
			if err := a.lib.store.Dictionary().Put(context.Background(), tm); err != nil {
				t.Fatal(err)
			}
		}
		ta, err := a.meetingTrackASR(context.Background(), meeting.SourceSystem)
		if err != nil {
			t.Fatal(err)
		}
		// The aliases go by the dictionary's switch alone, as in dictation.
		heard, want := "we use S G lang", "we use S G lang"
		if tc.dict {
			want = "we use SGLang"
		}
		if ta.Spoken != nil {
			heard = ta.Spoken(heard)
		}
		if heard != want {
			t.Errorf("%s: a line reads %q, want %q", tc.name, heard, want)
		}
		if !slices.Equal(ta.Hints, tc.want) || !slices.Equal(ta.StreamReq.Hints, tc.want) {
			t.Errorf("%s: file Hints %q, stream Hints %q; want %q", tc.name, ta.Hints, ta.StreamReq.Hints, tc.want)
		}
		if !strings.Contains(ta.Prompt, "A Zoom call about Voxt") || ta.StreamReq.Prompt != ta.Prompt {
			t.Errorf("%s: file Prompt %q, stream Prompt %q; want the speech context", tc.name, ta.Prompt, ta.StreamReq.Prompt)
		}
	}
}

// MTD knows only zh and en: a meeting in another language keeps the
// selected model's transcription instead of a forced wrong-language one.
// An unknown language keeps the selected model's transcription.
func TestMeetingDiarizerLanguageGate(t *testing.T) {
	provider := &meetingDiarizerFake{}
	for _, tc := range []struct {
		main string
		want bool
	}{
		{"zh-Hans", true},
		{"en", true},
		{"ko", false},
		{"ja", false},
		{"", false},
	} {
		t.Run(tc.main, func(t *testing.T) {
			a, _, _ := newTestApp(t)
			a.local = &meetingMTDLocal{provider: provider}
			a.prefs.General.MainLanguage = tc.main
			a.prefs.Features.Meeting.Speakers = true
			d, err := a.meetingDiarizer(context.Background())
			if err != nil {
				t.Fatal(err)
			}
			if (d != nil) != tc.want {
				t.Errorf("%s: diarizer %v", tc.main, d)
			}
		})
	}
}

// A meeting writes Chinese in the script its spoken language names, else
// dictation's (#4534); left to the model, in the Chinese the user reads.
func TestMeetingScript(t *testing.T) {
	for _, c := range []struct {
		main, meet string
		reads      []string
		want       string
	}{
		{"zh-Hans", "", nil, "zh-Hans"},
		{"zh-Hant", "", nil, "zh-Hant"},
		{"zh-Hans", "zh-Hant", nil, "zh-Hant"},
		{"zh-Hans", "ja", nil, ""},
		{"", "", []string{"zh-Hans-US", "en-US"}, "zh-Hans"}, // the user's Mac, an English Voxt
		{"en", "", []string{"en-US", "zh-Hant-TW"}, "zh-Hant"},
		{"", "", []string{"en-US"}, ""},
		{"", "en", []string{"zh-Hans-CN"}, ""},
	} {
		var s settings.Settings
		s.General.MainLanguage, s.Features.Meeting.Lang = c.main, c.meet
		if got := meetingScript(s, "en", c.reads); got != c.want {
			t.Errorf("main %q, meeting %q, reads %q: script %q, want %q", c.main, c.meet, c.reads, got, c.want)
		}
	}
	a, _, _ := newTestApp(t)
	a.local = &fakeLocal{ASRP: &fakeTranscriptions{}}
	a.prefs.General.MainLanguage = "zh-Hant"
	if ta, err := a.meetingTrackASR(context.Background(), meeting.SourceMic); err != nil || ta.Script != "zh-Hant" {
		t.Fatalf("track: script %q, %v", ta.Script, err)
	}
}

// meetingGateLocal lists MTD and Qwen3-ASR 1.7B (and System dictation
// with withSystem) and keeps the id it opened, for the Automatic
// language-gate tests.
type meetingGateLocal struct {
	local.NotInstalled
	opened     string
	withSystem bool
	stream     bool
}

func (l *meetingGateLocal) Installed(kind local.Kind) []local.Model {
	if kind == local.ASR {
		out := []local.Model{
			{Kind: local.ASR, ID: models.ASRMoss, Name: "MOSS-Transcribe-Diarize", Stream: true},
			{Kind: local.ASR, ID: models.ASRAccurate, Name: "Qwen3-ASR 1.7B (8bit)", Stream: true},
		}
		if l.withSystem {
			out = append(out, local.Model{Kind: local.ASR, ID: dictation.ModelID, Name: "System dictation", Stream: true})
		}
		return out
	}
	return nil
}

func (l *meetingGateLocal) ASR(_ context.Context, id string) (asr.Provider, local.Model, error) {
	m, ok := local.Choose(l.Installed(local.ASR), id)
	if !ok {
		return nil, local.Model{}, local.NotInstalledError(local.ASR, id)
	}
	l.opened = m.ID
	if l.stream {
		return fakeStreamer{}, m, nil
	}
	return &fakeTranscriptions{}, m, nil
}

// A meeting on Automatic follows the features' language gate (#4067):
// MTD knows only zh and en, so a Japanese meeting opens Qwen3-ASR and a
// meeting in a language no installed model knows opens nothing instead
// of the wrong-language model. An explicit choice is untouched, and an
// unknown language keeps the first installed, as before.
func TestMeetingTrackASRLanguageGate(t *testing.T) {
	for _, tc := range []struct {
		name, main, meetingLang, explicit, want string
	}{
		{"automatic picks the model that knows the language", "ja", "", "", models.ASRAccurate},
		{"automatic keeps MTD for Chinese", "zh", "", "", models.ASRMoss},
		{"the meeting's own language wins over the main one", "zh", "ja", "", models.ASRAccurate},
		{"unknown language keeps the first installed", "", "", "", models.ASRMoss},
		{"explicit MTD is untouched", "ja", "", models.ASRMoss, models.ASRMoss},
	} {
		t.Run(tc.name, func(t *testing.T) {
			l := &meetingGateLocal{}
			a, _, _ := newTestApp(t)
			a.local = l
			a.prefs.General.MainLanguage = tc.main
			a.prefs.Features.Meeting.Lang = tc.meetingLang
			a.prefs.Features.Meeting.ASR = tc.explicit
			a.prefs.Features.Meeting.Speakers = true // MTD is first only with speaker labels (TestMeetingSpeakerLabelsOffByDefault)
			if _, err := a.meetingTrackASR(context.Background(), meeting.SourceMic); err != nil {
				t.Fatal(err)
			}
			if l.opened != tc.want {
				t.Errorf("opened %s, want %s", l.opened, tc.want)
			}
			if tc.explicit == "" {
				if id, _ := a.firstOmniASR(); id != tc.want {
					t.Errorf("firstOmniASR %s, want %s", id, tc.want)
				}
			}
		})
	}
	t.Run("a language no installed model knows opens nothing", func(t *testing.T) {
		a, _, _ := newTestApp(t)
		a.local = &meetingGateLocal{}
		a.prefs.General.MainLanguage = "zz"
		if _, err := a.meetingTrackASR(context.Background(), meeting.SourceMic); !errors.Is(err, local.ErrNotInstalled) {
			t.Fatalf("err %v, want not installed", err)
		}
		if id, _ := a.firstOmniASR(); id != "" {
			t.Errorf("firstOmniASR %s, want none", id)
		}
	})
	t.Run("System dictation is the fallback nothing else knows", func(t *testing.T) {
		l := &meetingGateLocal{withSystem: true}
		a, _, _ := newTestApp(t)
		a.local = l
		a.prefs.General.MainLanguage = "zz"
		if _, err := a.meetingTrackASR(context.Background(), meeting.SourceMic); err != nil {
			t.Fatal(err)
		}
		if l.opened != dictation.ModelID {
			t.Errorf("opened %s, want System dictation", l.opened)
		}
	})
}

type fakeTrackVADModel struct {
	opens, closes int
}

func (m *fakeTrackVADModel) Speech(context.Context, []byte, int) ([]vad.Segment, error) {
	return nil, nil
}
func (m *fakeTrackVADModel) Open(context.Context) (vad.ModelStream, error) {
	m.opens++
	return &fakeTrackVADStream{m: m}, nil
}

type fakeTrackVADStream struct{ m *fakeTrackVADModel }

func (s *fakeTrackVADStream) Feed([]byte) ([]float64, error) { return []float64{0.05}, nil }
func (s *fakeTrackVADStream) Chunk() int                     { return 512 }
func (s *fakeTrackVADStream) Threshold() float64             { return 0.5 }
func (s *fakeTrackVADStream) Close()                         { s.m.closes++ }

type fakeVADASR struct {
	fakeTranscriptions
	model vad.Model
}

func (f *fakeVADASR) VAD() vad.Model { return f.model }

// #4683: meetingTrackASR passes the speech model's vad.Model (Silero) into
// TrackASR.VADModel instead of failing a type assertion to vad.ModelStream.
func TestMeetingTrackASRWiresVADModel(t *testing.T) {
	a, _, _ := newTestApp(t)
	model := &fakeTrackVADModel{}
	a.local = &fakeLocal{ASRP: &fakeVADASR{model: model}}
	ta, err := a.meetingTrackASR(context.Background(), meeting.SourceMic)
	if err != nil {
		t.Fatal(err)
	}
	if ta.VADModel != model {
		t.Fatalf("TrackASR.VADModel = %v, want %v", ta.VADModel, model)
	}
}

func TestMeetingLiveSpeakersKeepSelectedASR(t *testing.T) {
	if !liveSpeakersOn(runtime.GOOS) {
		t.Skip("live speaker labels run on macOS only (TestMeetingSpeakersOnWindows)")
	}
	a, _, _ := newTestApp(t)
	backend := &meetingGateLocal{stream: true}
	a.local = backend
	a.prefs.Features.Meeting.LiveSpeakers = true
	a.prefs.Features.Meeting.ASR = models.ASRAccurate
	checkDefault := func() {
		t.Helper()
		track, err := a.meetingTrackASR(context.Background(), meeting.SourceSystem)
		if err != nil || track.StreamReq.LiveResult || !track.StreamReq.NoPauseFinal {
			t.Errorf("inactive speaker model changed stream finalization: %+v %v", track.StreamReq, err)
		}
	}
	checkDefault()
	seedModels(t, a, models.SpeakerDiarization)
	a.local = backend
	a.prefs.Features.Meeting.Mode = "subtitles"
	checkDefault()
	a.prefs.Features.Meeting.Mode = ""
	for _, source := range []meeting.Source{meeting.SourceMic, meeting.SourceSystem} {
		track, err := a.meetingTrackASR(context.Background(), source)
		if err != nil {
			t.Fatal(err)
		}
		if backend.opened != models.ASRAccurate || !track.StreamReq.LiveResult {
			t.Fatalf("%s replaced ASR or reran the full stream: %s %+v", source, backend.opened, track.StreamReq)
		}
	}
	a.setMeetingSpeakers(speakersOff)
	if a.prefs.Features.Meeting.LiveSpeakers || a.prefs.Features.Meeting.ASR != models.ASRAccurate {
		t.Fatal("speaker toggle changed ASR")
	}
}
