package main

import (
	"cmp"
	"context"
	"fmt"
	"runtime"
	"slices"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/dict"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/lang"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
	"github.com/sgl-project/sglang-omni/Voxt/internal/omni"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

func (a *app) meetingVAD() vad.Model {
	if a.models == nil || a.models.Dir(models.VADSilero) == "" {
		return nil
	}
	a.omniMu.Lock()
	defer a.omniMu.Unlock()
	rt, err := a.omniRuntime()
	if err != nil {
		return nil
	}
	if v := a.omniSilero(rt); v != nil {
		return v
	}
	return nil
}

func (a *app) meetingMTDInstalled() bool {
	if a.local == nil {
		return false
	}
	for _, m := range a.local.Installed(local.ASR) {
		if m.ID == models.ASRMoss {
			return true
		}
	}
	return false
}

// meetingDiarizerAvailable says whether MOSS can run for this recording:
// installed, the meeting's language one MTD knows, and not on the Neural
// Engine (meeting_ane.go). The meeting's live speaker-label setting is
// deliberately not part of this: an import has its own speaker-labelled pass.
func (a *app) meetingDiarizerAvailable() bool {
	if a.meetingANE() != nil || !a.meetingMTDInstalled() {
		return false
	}
	// MTD knows only zh and en: a meeting in another language keeps the
	// selected model's transcription instead of a wrong-language one. An
	// empty hint means the language is unknown (SpeechLang stays empty on
	// purpose, #3398), so the same call.
	l := cmp.Or(a.prefs.Features.Meeting.Lang, session.SpeechLang(a.prefs, i18n.Locale()))
	if l == "" {
		return false
	}
	if spec, ok := omni.Lookup(models.ASRMoss); ok {
		if _, fit := lang.Match(spec.Languages, l); !fit {
			return false
		}
	}
	return true
}

// meetingMTDReady says whether a recorded meeting's final pass would give
// MOSS. Speaker labels are off by default for recordings; imports use
// meetingDiarizerAvailable instead and always request their speaker pass.
func (a *app) meetingMTDReady() bool {
	return a.prefs.Features.Meeting.Speakers && a.meetingDiarizerAvailable()
}

func (a *app) openMeetingDiarizer(ctx context.Context) (asr.Diarizer, error) {
	p, opened, err := a.local.ASR(ctx, models.ASRMoss)
	if err != nil {
		return nil, err
	}
	if opened.ID != models.ASRMoss {
		return nil, nil
	}
	d, ok := p.(asr.Diarizer)
	if !ok {
		return nil, fmt.Errorf("meeting: %s has no speaker diarization support", models.ASRMoss)
	}
	return d, nil
}

func (a *app) meetingDiarizer(ctx context.Context) (asr.Diarizer, error) {
	if !a.meetingMTDReady() {
		return nil, nil
	}
	return a.openMeetingDiarizer(ctx)
}

// meetingFinalDiarizer serves the final pass, whose caller decides whether
// speakers are wanted: a recorded meeting checks its setting, an import does not.
func (a *app) meetingFinalDiarizer(ctx context.Context) (asr.Diarizer, error) {
	if !a.meetingDiarizerAvailable() {
		return nil, nil
	}
	return a.openMeetingDiarizer(ctx)
}

// meetingAutomaticASR is the speech models a meeting on Automatic may
// open, first choice first: the features' language gate, and without
// speaker labels MTD after the others, so it is opened only when it is
// the one model that knows the language.
func (a *app) meetingAutomaticASR(installed []local.Model) []local.Model {
	gated := automaticSpeechFor(a.meetingLang(), installed)
	if a.prefs.Features.Meeting.Speakers {
		return gated
	}
	var others, mtd []local.Model
	for _, m := range gated {
		if m.ID == models.ASRMoss {
			mtd = append(mtd, m)
		} else {
			others = append(others, m)
		}
	}
	return append(others, mtd...)
}

// meetingTerms is the dictionary a meeting's tracks get: nil when it is
// off or will not read.
func (a *app) meetingTerms(ctx context.Context) []store.Term {
	if !a.prefs.Dictionary.Enabled {
		return nil
	}
	terms, _ := a.lib.store.Dictionary().List(ctx, "")
	return terms
}

// meetingSpoken replaces the dictionary's aliases by their terms in a
// meeting's lines, as dictation does in its transcript (session's
// spoken): it holds without a language model. nil without terms.
func meetingSpoken(terms []store.Term) func(string) string {
	if len(terms) == 0 {
		return nil
	}
	return func(text string) string { return dict.Replace(text, terms) }
}

// meetingLang is the language a meeting is spoken in: its own setting,
// else the main language's hint (#3387).
func (a *app) meetingLang() string {
	return cmp.Or(a.prefs.Features.Meeting.Lang, session.SpeechLang(a.prefs, i18n.Locale()))
}

func (a *app) meetingTrackASR(ctx context.Context, src meeting.Source) (meeting.TrackASR, error) {
	if e := a.meetingANE(); e != nil && ctx.Value(speechModelPass{}) == nil {
		ta := a.meetingANEASR(e)
		// The model takes no terms: the aliases are all the dictionary does here.
		ta.Spoken = meetingSpoken(a.meetingTerms(ctx))
		return ta, nil
	}
	id := strings.TrimSpace(a.prefs.Features.Meeting.ASR)
	if id == "" {
		// Automatic follows the features' rule (session_link.go's
		// resolver): a model the language gate keeps for the meeting's
		// language, so a meeting in a language MTD does not know never
		// lands on it (#4067).
		m, ok := local.Choose(a.meetingAutomaticASR(a.local.Installed(local.ASR)), "")
		if !ok {
			return meeting.TrackASR{}, local.NotInstalledError(local.ASR, id)
		}
		id = m.ID
	}
	p, info, err := a.local.ASR(ctx, id)
	if err != nil {
		return meeting.TrackASR{}, err
	}
	caps := p.Caps()
	l := a.meetingLang()
	// The dictionary terms and speech context dictation sends (#3988); a
	// dictionary that will not read leaves the meeting without terms.
	terms := a.meetingTerms(ctx)
	hints := session.SpeechHints(a.prefs, terms)
	prompt := session.SpeechContext(a.prefs, i18n.Locale(), info.ID, hints)
	// The pieces dictation cuts a long recording into, with the same rows.
	pieces := session.PieceTuning(a.prefs.Tuning.ASR)
	ta := meeting.TrackASR{Caps: caps, Lang: l, Prompt: prompt, Hints: hints, Spoken: meetingSpoken(terms), StreamReq: asr.StreamRequest{Lang: l, Prompt: prompt, Hints: hints, NoPauseFinal: true, PieceTuning: pieces}}
	if pc, ok := p.(asr.PieceCutter); ok {
		if policy, ok := pc.Pieces(pieces); ok {
			ta.Pieces = policy
		}
	}
	ta.Script = meetingScript(a.prefs, i18n.Locale(), readingLanguages())
	mode := meetingModeFrom(meeting.Mode(a.prefs.Features.Meeting.Mode))
	if a.meetMgr != nil { // the meeting's own, which may not be the one last picked
		mode = cmp.Or(a.meetMgr.Current().Mode, mode)
	}
	if caps.Stream && a.liveMeetingSpeakers(mode) {
		// Meeting finalization owns the full pass. Stream shutdown drains
		// live words instead of re-decoding an entire meeting at each pause.
		ta.StreamReq.LiveResult = true
	}
	if ft, ok := p.(asr.FileTranscriber); ok && caps.File {
		ta.File = ft
	}
	if st, ok := p.(asr.Streamer); ok && caps.Stream {
		ta.Streamer = st
	}
	if va, ok := p.(local.VoiceActivity); ok {
		ta.VADModel = va.VAD()
	}
	if ta.VADModel == nil {
		ta.VADModel = a.meetingVAD()
	}
	return ta, nil
}

// meetingScript is the script a meeting writes Chinese in, "zh-Hans" or
// "zh-Hant" ("": the speech model's): the one its spoken language names,
// else dictation's (#4534). With the language left to the model, Chinese
// it hears follows the Chinese the user reads even when the main language
// is another (11-25: an English Voxt on a Mac reading zh-Hans got 嵐 and
// 為 in a Chinese meeting).
func meetingScript(s settings.Settings, locale string, reads []string) string {
	main := cmp.Or(s.Features.Meeting.Lang, session.MainLanguage(s, locale))
	if c := lang.Canonical(main); s.Features.Meeting.Lang == "" && c != "zh" && c != "yue" {
		main = "zh"
	}
	return lang.ChineseScript(main, append(slices.Clip(reads), locale))
}

// Live voice labels have their own audio-only model and do not replace ASR.
func (a *app) liveMeetingSpeakers(mode meeting.Mode) bool {
	return mode.Diarize() && a.prefs.Features.Meeting.LiveSpeakers && a.meetingSpeakerReady()
}

func (a *app) meetingSpeakerReady() bool {
	return liveSpeakersOn(runtime.GOOS) && a.models != nil && a.models.Installed(models.SpeakerDiarization)
}

// liveSpeakersOn reports whether goos can label speakers as they speak.
// The model is Core ML's, run by a Swift program in the app bundle
// (Resources/speaker): Windows has neither.
func liveSpeakersOn(goos string) bool { return goos != "windows" }
