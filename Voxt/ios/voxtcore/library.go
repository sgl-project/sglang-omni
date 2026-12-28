package voxtcore

// Settings between the Mac and the iPhone, with no server: the app reads a
// Voxt library file (Settings → Storage → Export library on the Mac, or
// this app's own export) and writes one the Mac imports. The file and its
// reading are the Mac's (internal/datadir); this file only maps its
// portable settings onto the iOS app's, which have one language model and
// one speech service for all features.

import (
	"context"
	"net/url"
	"os"
	"slices"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/datadir"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/providers"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/snippet"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

const (
	MethodLibraryRead  = "library.read"
	MethodLibraryWrite = "library.write"
)

// Skipped names a setting of the file the iPhone cannot take.
const (
	// SkippedLocalLLM: the Mac's features use a model that runs on the Mac.
	SkippedLocalLLM = "local-llm"
	// SkippedLocalASR: the Mac recognises speech with a model on the Mac.
	SkippedLocalASR = "local-asr"
	// SkippedSignInLLM: the Mac's language model is reached by signing in
	// (ChatGPT), which the iOS app does not offer yet.
	SkippedSignInLLM = "sign-in-llm"
)

// Library is the iOS app's view of a library file's settings. API keys
// are in Keys only when the file was exported with "Include API keys".
type Library struct {
	MainLanguage    string           `json:"mainLanguage,omitempty"`
	OtherLanguages  []string         `json:"otherLanguages,omitempty"`
	Transcribe      Feature          `json:"transcribe"`
	Translate       Feature          `json:"translate"`
	TargetLanguage  string           `json:"targetLanguage,omitempty"`
	Rewrite         Feature          `json:"rewrite"`
	LanguageModel   *Provider        `json:"languageModel,omitempty"`
	LanguageModels  []Provider       `json:"languageModels,omitempty"`
	Speech          *SpeechProvider  `json:"speech,omitempty"`
	SpeechProviders []SpeechProvider `json:"speechProviders,omitempty"`
	Dictionary      LibraryDict      `json:"dictionary"`
	Snippets        []Snippet        `json:"snippets,omitempty"`
	Skipped         []string         `json:"skipped,omitempty"`
	// Keys are API keys by the iPhone's Keychain account ("llm.openai",
	// "asr.remote"), when the file has them: the other device ticked
	// "Include API keys".
	Keys map[string]string `json:"keys,omitempty"`
}

// speechAccount is the iPhone's Keychain account for a speech service
// (VoxtKit's KeyAccount.speech); the Mac's is "asr.<id>".
func speechAccount(id string) string {
	if id == "" || id == "openai" {
		return "asr.remote"
	}
	return "asr." + id
}

// moveKey copies from[fromAcct] to to[toAcct] when there is one.
func moveKey(to *map[string]string, from map[string]string, toAcct, fromAcct string) {
	if v := from[fromAcct]; v != "" {
		if *to == nil {
			*to = map[string]string{}
		}
		(*to)[toAcct] = v
	}
}

// LibraryDict is the dictionary's switch, speech context, notes and enabled terms.
type LibraryDict struct {
	Enabled       bool   `json:"enabled"`
	SpeechContext string `json:"speechContext,omitempty"`
	Notes         string `json:"notes,omitempty"`
	NotesOff      bool   `json:"notesOff,omitempty"`
	Terms         []Term `json:"terms,omitempty"`
}

// LibraryPath is a library file's path in the app's sandbox, and the
// SQLite library the app ships (useSQLite).
type LibraryPath struct {
	Path   string `json:"path"`
	SQLite string `json:"sqlite,omitempty"`
	// Snippets are this iPhone's: a file snippet whose trigger is one of
	// theirs to dictation (snippet.SameTrigger) takes its spelling, so the
	// import updates it in place of adding a second.
	Snippets []Snippet `json:"snippets,omitempty"`
}

// LibraryWrite is a library to write at Path.
type LibraryWrite struct {
	Path    string  `json:"path"`
	SQLite  string  `json:"sqlite,omitempty"`
	Library Library `json:"library"`
}

// useSQLite points mygo's SQLite plugin at path, the library the iOS app
// embeds (scripts/build-core.sh: its wrapper over the system SQLite). The
// app cannot set MYGO_SQLITE_LIBRARY itself: Go copied the environment
// when the app loaded the core. An environment that names one wins.
func useSQLite(path string) {
	if path != "" && os.Getenv("MYGO_SQLITE_LIBRARY") == "" {
		os.Setenv("MYGO_SQLITE_LIBRARY", path)
	}
}

// ReadLibrary reads the library file at path for the iOS settings; have
// are this iPhone's snippets (LibraryPath.Snippets).
func ReadLibrary(ctx context.Context, path string, have []Snippet) (Library, error) {
	lib, err := datadir.ReadPortable(ctx, path)
	if err != nil {
		return Library{}, err
	}
	out := libraryOf(lib)
	for i, s := range out.Snippets {
		if j := slices.IndexFunc(have, func(h Snippet) bool { return snippet.SameTrigger(h.Trigger, s.Trigger) }); j >= 0 {
			out.Snippets[i].Trigger = have[j].Trigger
		}
	}
	return out, nil
}

// WriteLibrary writes l as a library file at path.
func WriteLibrary(ctx context.Context, path string, l Library) error {
	return datadir.WritePortable(ctx, portableOf(l), path)
}

func libraryOf(lib datadir.PortableLibrary) Library {
	p := lib.Settings
	basicCleanup := p.Transcribe.Cleanup
	out := Library{
		MainLanguage: p.MainLanguage, OtherLanguages: p.OtherLanguages,
		// The iPhone's clean-up switch is whether the language model runs
		// at all, while BasicCleanup preserves the Mac's built-in clean-up
		// rules toggle losslessly across round-trips.
		Transcribe:     Feature{Cleanup: p.Transcribe.Enhance && (p.Transcribe.Cleanup || p.Transcribe.Structure || p.Transcribe.Prompt != ""), BasicCleanup: &basicCleanup, Structure: p.Transcribe.Structure, Prompt: p.Transcribe.Prompt, OmitTrailingPeriod: p.Transcribe.OmitTrailingPeriod, ChineseSpacing: p.Transcribe.ChineseSpacing},
		Translate:      Feature{Cleanup: p.Translate.Cleanup, Prompt: p.Translate.Prompt},
		TargetLanguage: p.Translate.Target,
		Rewrite:        Feature{Cleanup: p.Rewrite.Cleanup, Prompt: p.Rewrite.Prompt},
		Dictionary: LibraryDict{
			Enabled:       p.Dictionary.Enabled,
			SpeechContext: p.Dictionary.SpeechContext,
			Notes:         p.Dictionary.Notes,
			NotesOff:      p.Dictionary.NotesOff,
		},
	}
	usable := slices.DeleteFunc(slices.Clone(p.LLM), func(pr settings.Provider) bool {
		preset, ok := llm.LookupPreset(pr.ID)
		return !ok || preset.SignIn || isLoopbackEndpoint(pr.Endpoint) // as Presets: the iPhone cannot use it
	})
	for _, m := range usable {
		out.LanguageModels = append(out.LanguageModels, Provider{Preset: m.ID, BaseURL: m.Endpoint, Model: m.Model})
		moveKey(&out.Keys, lib.Keys, "llm."+m.ID, "llm."+m.ID)
	}
	if m, ok := chosen(usable, p.Transcribe.LLM); ok {
		out.LanguageModel = &Provider{Preset: m.ID, BaseURL: m.Endpoint, Model: m.Model}
	} else if len(p.LLM) > 0 {
		out.Skipped = append(out.Skipped, SkippedSignInLLM)
	}
	if p.Transcribe.LLM != "" && !has(p.LLM, p.Transcribe.LLM) {
		out.Skipped = append(out.Skipped, SkippedLocalLLM)
	}
	usableASR := slices.DeleteFunc(slices.Clone(p.ASR), func(pr settings.Provider) bool {
		_, ok := providers.LookupSpeech(pr.ID)
		return !ok || isLoopbackEndpoint(pr.Endpoint)
	})
	for _, a := range usableASR {
		out.SpeechProviders = append(out.SpeechProviders, SpeechProvider{
			Preset:            a.ID,
			Endpoint:          a.Endpoint,
			Model:             a.Model,
			AppID:             a.AppID,
			RecognitionPrompt: a.RecognitionPrompt,
			SpeechTransport:   a.SpeechTransport,
		})
		moveKey(&out.Keys, lib.Keys, speechAccount(a.ID), "asr."+a.ID)
	}
	// Portable vs Device-Local boundary (Voxt/docs/asr-protocol-proposal.md):
	// activate remote speech ONLY when the exporting device's active ASR is a
	// portable (non-loopback) remote provider. When the Mac uses a local MLX
	// engine (e.g. "asr.moss", "asr.accurate", "") or a loopback endpoint,
	// import all saved remote SpeechProviders + keys while keeping out.Speech
	// nil so iOS keeps its own active speech engine.
	if a, ok := find(usableASR, p.Transcribe.ASR); ok {
		out.Speech = &SpeechProvider{
			Preset:            a.ID,
			Endpoint:          a.Endpoint,
			Model:             a.Model,
			AppID:             a.AppID,
			RecognitionPrompt: a.RecognitionPrompt,
			SpeechTransport:   a.SpeechTransport,
		}
	} else {
		out.Skipped = append(out.Skipped, SkippedLocalASR)
	}
	// Preserve recency-first priority (UpdatedAt DESC, matching Mac dict.Hints)
	// so bounded keyterms providers (e.g. 20-term hosted MOSS) select the exact
	// same top terms across Mac and iOS.
	enabledTerms := make([]store.Term, 0, len(lib.Terms))
	for _, t := range lib.Terms {
		if t.Enabled {
			enabledTerms = append(enabledTerms, t)
		}
	}
	slices.SortStableFunc(enabledTerms, func(a, b store.Term) int {
		if b.UpdatedAt.After(a.UpdatedAt) {
			return 1
		}
		if a.UpdatedAt.After(b.UpdatedAt) {
			return -1
		}
		return 0
	})
	for _, t := range enabledTerms {
		out.Dictionary.Terms = append(out.Dictionary.Terms, Term{Term: t.Term, Aliases: t.Aliases})
	}
	// One per trigger as dictation hears it: a later one in the file
	// updates the earlier (snippet.Merge, as the Mac imports).
	merged, _, _ := snippet.Merge(snippet.List{}, lib.Snippets, func() string { return "" })
	for _, s := range merged.Snippets {
		out.Snippets = append(out.Snippets, Snippet{Trigger: s.Trigger, Text: s.Text})
	}
	return out
}

func portableOf(l Library) datadir.PortableLibrary {
	macCleanup := true
	if l.Transcribe.BasicCleanup != nil {
		macCleanup = *l.Transcribe.BasicCleanup
	}
	p := settings.Portable{
		MainLanguage: l.MainLanguage, OtherLanguages: l.OtherLanguages,
		Transcribe: settings.PortableFeature{Enhance: l.Transcribe.Cleanup, Cleanup: macCleanup, Structure: l.Transcribe.Structure, Prompt: l.Transcribe.Prompt, OmitTrailingPeriod: l.Transcribe.OmitTrailingPeriod, ChineseSpacing: l.Transcribe.ChineseSpacing},
		Translate:  settings.PortableFeature{Cleanup: l.Translate.Cleanup, Prompt: l.Translate.Prompt, Target: l.TargetLanguage},
		Rewrite:    settings.PortableFeature{Cleanup: l.Rewrite.Cleanup, Prompt: l.Rewrite.Prompt},
		Dictionary: settings.PortableDictText{
			Enabled:       l.Dictionary.Enabled,
			SpeechContext: l.Dictionary.SpeechContext,
			Notes:         l.Dictionary.Notes,
			NotesOff:      l.Dictionary.NotesOff,
		},
	}
	for _, m := range l.LanguageModels {
		if m.Preset != "" {
			p.LLM = upsertPortableProvider(p.LLM, settings.Provider{ID: m.Preset, Endpoint: m.BaseURL, Model: m.Model})
		}
	}
	if m := l.LanguageModel; m != nil && m.Preset != "" {
		p.LLM = upsertPortableProvider(p.LLM, settings.Provider{ID: m.Preset, Endpoint: m.BaseURL, Model: m.Model})
		p.Transcribe.LLM, p.Translate.LLM, p.Rewrite.LLM = m.Preset, m.Preset, m.Preset
	} else if len(p.LLM) > 0 {
		id := p.LLM[0].ID
		p.Transcribe.LLM, p.Translate.LLM, p.Rewrite.LLM = id, id, id
	}
	for _, s := range l.SpeechProviders {
		if s.Preset != "" {
			p.ASR = upsertPortableProvider(p.ASR, settings.Provider{
				ID:                s.Preset,
				Endpoint:          s.Endpoint,
				Model:             s.Model,
				AppID:             s.AppID,
				RecognitionPrompt: s.RecognitionPrompt,
				SpeechTransport:   s.SpeechTransport,
			})
		}
	}
	// When iOS uses an on-device speech engine (l.Speech == nil), leave
	// Transcribe/Translate/Rewrite ASR unset ("") so importing onto a Mac
	// preserves the Mac's active local MLX model instead of overwriting it.
	if s := l.Speech; s != nil && s.Preset != "" {
		p.ASR = upsertPortableProvider(p.ASR, settings.Provider{
			ID:                s.Preset,
			Endpoint:          s.Endpoint,
			Model:             s.Model,
			AppID:             s.AppID,
			RecognitionPrompt: s.RecognitionPrompt,
			SpeechTransport:   s.SpeechTransport,
		})
		p.Transcribe.ASR, p.Translate.ASR, p.Rewrite.ASR = s.Preset, s.Preset, s.Preset
	}
	out := datadir.PortableLibrary{Settings: p, Terms: dictTerms(l.Dictionary.Terms)}
	for _, m := range p.LLM {
		moveKey(&out.Keys, l.Keys, "llm."+m.ID, "llm."+m.ID)
	}
	for _, s := range p.ASR {
		moveKey(&out.Keys, l.Keys, "asr."+s.ID, speechAccount(s.ID))
	}
	for _, s := range l.Snippets {
		out.Snippets = append(out.Snippets, snippet.Snippet{Trigger: s.Trigger, Text: s.Text})
	}
	return out
}

// chosen is the service id names, else the first one set up.
func chosen(list []settings.Provider, id string) (settings.Provider, bool) {
	if p, ok := find(list, id); ok {
		return p, true
	}
	if len(list) > 0 {
		return list[0], true
	}
	return settings.Provider{}, false
}

func find(list []settings.Provider, id string) (settings.Provider, bool) {
	if i := slices.IndexFunc(list, func(p settings.Provider) bool { return p.ID == id }); id != "" && i >= 0 {
		return list[i], true
	}
	return settings.Provider{}, false
}

func has(list []settings.Provider, id string) bool {
	_, ok := find(list, id)
	return ok
}

func isLoopbackEndpoint(raw string) bool {
	s := strings.TrimSpace(raw)
	if s == "" {
		return false
	}
	u, err := url.Parse(s)
	return err == nil && u.Hostname() != "" && core.IsLoopback(u.Hostname())
}

func upsertPortableProvider(list []settings.Provider, p settings.Provider) []settings.Provider {
	if i := slices.IndexFunc(list, func(x settings.Provider) bool { return x.ID == p.ID }); i >= 0 {
		list[i] = p
		return list
	}
	return append(list, p)
}
