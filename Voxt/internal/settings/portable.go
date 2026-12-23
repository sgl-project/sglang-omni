package settings

import "slices"

// Portable is the part of the settings that means the same on every Mac
// and on the iPhone: the languages, what each feature does with the
// language model and which services it uses, the remote services set up
// (their keys stay in each device's Keychain) and the dictionary's
// switches and notes. A settings-only import (internal/datadir's
// ReadPortable: Settings → Storage on macOS, the iOS app) applies these
// and keeps the rest of the device's settings: shortcuts, appearance,
// audio devices, local models.
type Portable struct {
	MainLanguage   string           `json:"mainLanguage,omitempty"`
	OtherLanguages []string         `json:"otherLanguages,omitempty"`
	Transcribe     PortableFeature  `json:"transcribe"`
	Translate      PortableFeature  `json:"translate"`
	Rewrite        PortableFeature  `json:"rewrite"`
	LLM            []Provider       `json:"llm,omitempty"`
	ASR            []Provider       `json:"asr,omitempty"`
	Dictionary     PortableDictText `json:"dictionary"`
}

// PortableFeature is a feature's portable settings. Enhance, Structure,
// OmitTrailingPeriod and ChineseSpacing are Transcribe's, Target Translate's.
type PortableFeature struct {
	LLM                string `json:"llm,omitempty"`
	ASR                string `json:"asr,omitempty"`
	Prompt             string `json:"prompt,omitempty"`
	Enhance            bool   `json:"enhance,omitempty"`
	Cleanup            bool   `json:"cleanup"`
	Structure          bool   `json:"structure,omitempty"`
	OmitTrailingPeriod bool   `json:"omitTrailingPeriod,omitempty"`
	ChineseSpacing     string `json:"chineseSpacing,omitempty"`
	Target             string `json:"target,omitempty"`
}

// PortableDictText is the dictionary's switch, speech context, and notes; its
// terms travel as terms (store.Dictionary).
type PortableDictText struct {
	Enabled       bool   `json:"enabled"`
	SpeechContext string `json:"speechContext,omitempty"`
	Notes         string `json:"notes,omitempty"`
}

// PortableOf is s's portable part.
func PortableOf(s Settings) Portable {
	f := s.Features
	return Portable{
		MainLanguage:   s.General.MainLanguage,
		OtherLanguages: slices.Clone(s.General.OtherLanguages),
		Transcribe: PortableFeature{LLM: f.Transcribe.LLM, ASR: f.Transcribe.ASR, Prompt: f.Transcribe.Prompt,
			Enhance: f.Transcribe.Enhance, Cleanup: f.Transcribe.Cleanup, Structure: f.Transcribe.Structure,
			OmitTrailingPeriod: f.Transcribe.OmitTrailingPeriod, ChineseSpacing: f.Transcribe.ChineseSpacing},
		Translate: PortableFeature{LLM: f.Translate.LLM, ASR: f.Translate.ASR, Prompt: f.Translate.Prompt,
			Cleanup: f.Translate.Cleanup, Target: f.Translate.Target},
		Rewrite: PortableFeature{LLM: f.Rewrite.LLM, ASR: f.Rewrite.ASR, Prompt: f.Rewrite.Prompt,
			Cleanup: f.Rewrite.Cleanup},
		LLM:        slices.Clone(s.Providers.LLM),
		ASR:        slices.Clone(s.Providers.ASR),
		Dictionary: PortableDictText{Enabled: s.Dictionary.Enabled, SpeechContext: s.Dictionary.SpeechContext, Notes: s.Dictionary.Notes},
	}
}

// Apply writes p over s's portable part, on a device with no API keys
// (ApplyKeys).
func (p Portable) Apply(s *Settings) { p.ApplyKeys(s, nil) }

// ApplyKeys writes p over s's portable part. A value p leaves empty (a
// language, a prompt, the dictionary notes) keeps s's. A service in p
// updates the one with its id in s; s's other services stay. hasKey
// reports whether this device keeps an API key for a Keychain account
// ("llm.openai"): such a service keeps this device's address (its usual
// one if s has not got it), so a file cannot send that key elsewhere. A
// feature keeps its own model when p names one s has not got (a local
// model of another device).
func (p Portable) ApplyKeys(s *Settings, hasKey func(account string) bool) {
	if p.MainLanguage != "" {
		s.General.MainLanguage = p.MainLanguage
	}
	if len(p.OtherLanguages) > 0 {
		s.General.OtherLanguages = slices.Clone(p.OtherLanguages)
	}
	s.Providers.LLM = upsertProviders(s.Providers.LLM, p.LLM, "llm.", hasKey)
	s.Providers.ASR = upsertProviders(s.Providers.ASR, p.ASR, "asr.", hasKey)
	f := &s.Features
	p.Transcribe.applyTo(&f.Transcribe.Feature, s)
	f.Transcribe.Enhance, f.Transcribe.Cleanup, f.Transcribe.Structure = p.Transcribe.Enhance, p.Transcribe.Cleanup, p.Transcribe.Structure
	f.Transcribe.OmitTrailingPeriod = p.Transcribe.OmitTrailingPeriod
	if p.Transcribe.ChineseSpacing != "" {
		f.Transcribe.ChineseSpacing = p.Transcribe.ChineseSpacing
	}
	p.Translate.applyTo(&f.Translate.Feature, s)
	f.Translate.Cleanup = p.Translate.Cleanup
	if p.Translate.Target != "" {
		f.Translate.Target = p.Translate.Target
	}
	p.Rewrite.applyTo(&f.Rewrite.Feature, s)
	f.Rewrite.Cleanup = p.Rewrite.Cleanup
	s.Dictionary.Enabled = p.Dictionary.Enabled
	if p.Dictionary.SpeechContext != "" {
		s.Dictionary.SpeechContext = p.Dictionary.SpeechContext
	}
	if p.Dictionary.Notes != "" {
		s.Dictionary.Notes = p.Dictionary.Notes
	}
}

func (p PortableFeature) applyTo(f *Feature, s *Settings) {
	if p.Prompt != "" {
		f.Prompt = p.Prompt
	}
	if p.LLM != "" && hasProvider(s.Providers.LLM, p.LLM) {
		f.LLM = p.LLM
	}
	if p.ASR != "" && hasProvider(s.Providers.ASR, p.ASR) {
		f.ASR = p.ASR
	}
}

func hasProvider(list []Provider, id string) bool {
	return slices.ContainsFunc(list, func(p Provider) bool { return p.ID == id })
}

// upsertProviders adds in to have by id. account+id is a service's
// Keychain account (providers.Account).
func upsertProviders(have, in []Provider, account string, hasKey func(string) bool) []Provider {
	out := slices.Clone(have)
	for _, p := range in {
		i := slices.IndexFunc(out, func(h Provider) bool { return h.ID == p.ID })
		if hasKey != nil && hasKey(account+p.ID) {
			p.Endpoint = ""
			if i >= 0 {
				p.Endpoint = out[i].Endpoint
			}
		}
		if i >= 0 {
			out[i] = p
		} else {
			out = append(out, p)
		}
	}
	return out
}
