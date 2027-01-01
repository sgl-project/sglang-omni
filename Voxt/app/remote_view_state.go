package main

// Serializable display state for the Language models page and its remote
// service cards. Builders take all locale, clock and domain values as input.

import (
	"fmt"
	"net/url"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/providers"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

const (
	remoteStatusNeutral = "neutral"
	remoteStatusWarning = "warning"
	remoteStatusDanger  = "danger"
	remoteStatusSuccess = "success"
)

// remoteOptionViewState is one choice of a select; Custom marks a wait an
// earlier version saved, shown but not offered.
type remoteOptionViewState struct {
	Title  string `json:"title"`
	Value  string `json:"value"`
	Custom bool   `json:"custom,omitempty"`
}

type remoteBackBarViewState struct {
	Text string `json:"text"`
}

type remoteViewState struct {
	TaskModelHint string                  `json:"task_model_hint,omitempty"`
	BackBar       *remoteBackBarViewState `json:"back_bar,omitempty"`
	Cards         remoteCardsViewState    `json:"cards"`
	Dialog        *remoteDialogViewState  `json:"dialog,omitempty"`
}

// remoteOrderRow is a service in If one fails, and whether it can move up or down.
type remoteOrderRow struct {
	ID   string `json:"id"`
	Name string `json:"name"`
	Up   bool   `json:"up,omitempty"`
	Down bool   `json:"down,omitempty"`
}

type remotePageStateInput struct {
	BackBarText string
	Cards       remoteCardsStateInput
	Dialog      *remoteDialogStateInput
}

type remoteCardsViewState struct {
	Kind   string                    `json:"kind"`
	Groups []remoteServiceGroupState `json:"groups"`
	// AddCustom: the custom server is set up, so another can be added.
	AddCustom bool `json:"addCustom,omitempty"`
}

type remoteServiceGroupState struct {
	Key     string                    `json:"key"`
	Title   string                    `json:"title"`
	Caption string                    `json:"caption,omitempty"`
	Cards   []remoteProviderCardState `json:"cards"`
}

type remoteProviderCardState struct {
	Kind         string                    `json:"kind"`
	ID           string                    `json:"id"`
	Account      string                    `json:"account"`
	Name         string                    `json:"name"`
	Model        string                    `json:"model"`
	Used         string                    `json:"used,omitempty"`
	Where        string                    `json:"where"`
	Realtime     bool                      `json:"realtime,omitempty"`
	Streaming    *remoteStreamingViewState `json:"streaming,omitempty"`
	Configured   bool                      `json:"configured"`
	Missing      string                    `json:"missing,omitempty"`
	Status       string                    `json:"status"`
	StatusText   string                    `json:"status_text"`
	KeyText      string                    `json:"key_text,omitempty"`
	KeyStatus    string                    `json:"key_status,omitempty"`
	Test         *remoteTestViewState      `json:"test,omitempty"`
	TestDisabled bool                      `json:"test_disabled,omitempty"`
}

type remoteStreamingViewState struct {
	On        bool `json:"on"`
	CanChange bool `json:"can_change,omitempty"`
}

type remoteTestViewState struct {
	State       string `json:"state"`
	Code        string `json:"code,omitempty"`
	Text        string `json:"text,omitempty"`
	LongText    string `json:"long_text,omitempty"`
	Tooltip     string `json:"tooltip,omitempty"`
	LongTooltip string `json:"long_tooltip,omitempty"`
}

type remoteCardsStateInput struct {
	Kind     local.Kind
	Services []remoteServiceStateInput
}

type remoteServiceStateInput struct {
	Service    service
	Setup      settings.Provider
	Configured bool
	Missing    string
	Used       string
	Mask       string
	KeyRead    bool
	KeySpaced  bool
	Test       providerTest
	HasTest    bool
}

func buildRemotePageViewState(translator *i18n.Translator, input remotePageStateInput) remoteViewState {
	state := remoteViewState{
		Cards: buildRemoteCardsViewState(translator, input.Cards),
	}
	if input.BackBarText != "" {
		state.BackBar = &remoteBackBarViewState{Text: input.BackBarText}
	}
	if input.Dialog != nil {
		dialog := buildRemoteDialogViewState(translator, *input.Dialog)
		state.Dialog = &dialog
	}
	return state
}

func buildRemoteCardsViewState(translator *i18n.Translator, input remoteCardsStateInput) remoteCardsViewState {
	state := remoteCardsViewState{Kind: string(input.Kind)}
	nameCounts := map[string]int{}
	for _, serviceInput := range input.Services {
		nameCounts[customServiceName(serviceInput.Service.kind, serviceInput.Setup)]++
	}
	var mine, here, online []remoteProviderCardState
	for _, serviceInput := range input.Services {
		card := buildRemoteProviderCardState(translator, serviceInput)
		if name := customServiceName(serviceInput.Service.kind, serviceInput.Setup); name != "" {
			card.Name = customServiceNameWithDuplicates(serviceInput.Service.kind, serviceInput.Setup, nameCounts[name] > 1)
		}
		switch {
		case serviceInput.Configured:
			mine = append(mine, card)
		case onThisMac(serviceInput.Service.endpoint):
			here = append(here, card)
		default:
			online = append(online, card)
		}
	}
	if input.Kind == local.ASR {
		if len(mine) > 0 {
			state.Groups = append(state.Groups, remoteServiceGroupState{Key: "remote-asr-mine", Title: translator.T("Set up"), Cards: mine})
		}
		if rest := append(here, online...); len(rest) > 0 {
			state.Groups = append(state.Groups, remoteServiceGroupState{Key: "remote-asr-online", Title: translator.T("Online services"), Caption: translator.T("A service gets your recordings only for the features you choose it for."), Cards: rest})
		}
		return state
	}
	for _, sv := range input.Services {
		state.AddCustom = state.AddCustom || sv.Configured && sv.Service.id == llm.Custom
	}
	// Under "On this Mac" and "Online services" the heading already says where a service runs.
	for i := range here {
		here[i].Where = ""
	}
	for i := range online {
		online[i].Where = ""
	}
	// A custom OpenAI-compatible server is the least overhead way in: put it
	// before the named cloud presets, without moving any local service.
	var custom, presets []remoteProviderCardState
	for _, card := range online {
		if llm.IsCustom(card.ID) {
			custom = append(custom, card)
		} else {
			presets = append(presets, card)
		}
	}
	online = append(custom, presets...)
	if len(mine) > 0 {
		state.Groups = append(state.Groups, remoteServiceGroupState{Key: "remote-mine", Title: translator.T("Set up"), Cards: mine})
	}
	if len(online) > 0 {
		state.Groups = append(state.Groups, remoteServiceGroupState{Key: "remote-online", Title: translator.T("Online services"), Cards: online})
	}
	if len(here) > 0 {
		state.Groups = append(state.Groups, remoteServiceGroupState{Key: "remote-here", Title: i18n.PlatformFor(translator, "On this Mac", "On this PC"), Caption: i18n.PlatformFor(translator, "Free, and the text stays on this Mac.", "Free, and the text stays on this PC."), Cards: here})
	}
	return state
}

func buildRemoteProviderCardState(translator *i18n.Translator, input remoteServiceStateInput) remoteProviderCardState {
	sv := input.Service
	account := providers.Account(sv.kind, sv.id)
	card := remoteProviderCardState{
		Kind: string(sv.kind), ID: sv.id, Account: account, Name: sv.name, Used: input.Used,
		Configured: input.Configured, Missing: input.Missing, Status: remoteStatusSuccess, StatusText: translator.T("Ready"),
	}
	card.Model = setupModel(sv.kind, input.Setup)
	if name := customServiceName(sv.kind, input.Setup); name != "" {
		card.Name = name
		card.Model = uitext.PresetName(sv.id)
	}
	if card.Model == "" {
		card.Model = translator.T("Model not chosen")
	}
	card.Where = whereTextFor(translator, sv, input.Setup)
	realtime := sv.speech.Streams(setupModel(sv.kind, input.Setup))
	if _, known := providers.LookupSpeech(input.Setup.ID); known {
		realtime = providers.SpeechStreaming(input.Setup)
	}
	card.Realtime = sv.kind == local.ASR && realtime
	if sv.kind == local.ASR {
		if stream, file := providers.SpeechRoutes(input.Setup); stream {
			card.Streaming = &remoteStreamingViewState{On: providers.SpeechStreaming(input.Setup), CanChange: file}
		}
	}
	if !input.Configured {
		card.Status, card.StatusText = remoteStatusNeutral, translator.T("Not set up")
	}
	if input.Configured {
		switch input.Missing {
		case providers.MissingKey:
			card.Status = remoteStatusWarning
			if sv.signIn {
				card.StatusText = translator.T("Sign-in needed")
			} else {
				card.StatusText = translator.T("API key needed")
			}
		case providers.MissingEndpoint:
			card.Status, card.StatusText = remoteStatusWarning, translator.T("No address")
		case providers.MissingAddress:
			card.Status, card.StatusText = remoteStatusWarning, translator.T("Address not allowed")
		case providers.MissingModel:
			card.Status, card.StatusText = remoteStatusWarning, translator.T("No model")
		default:
			if input.HasTest && !input.Test.running && input.Test.res.Err != nil {
				card.Status, card.StatusText = remoteStatusDanger, translator.T("Test failed")
			}
		}
	}
	card.KeyText, card.KeyStatus = input.Mask, remoteStatusNeutral
	switch {
	case input.Mask == "" && !input.KeyRead:
		card.KeyText = "…"
	case input.Missing != "":
		card.KeyText, card.KeyStatus = card.StatusText, remoteStatusWarning
	case input.KeySpaced:
		card.KeyText, card.KeyStatus = translator.T("Key has a space"), remoteStatusWarning
	case input.Mask == "":
		card.KeyText, card.KeyStatus = translator.T("No key"), "muted"
	}
	if input.Configured && input.Missing == "" && input.HasTest {
		test := buildRemoteTestViewState(translator, input.Test, sv, input.Setup)
		card.Test = &test
		card.TestDisabled = input.Test.running
	}
	return card
}

// buildRemoteTestViewState says how a test of the service went: "Replied in
// 1.4 s", or why not.
func buildRemoteTestViewState(translator *i18n.Translator, test providerTest, sv service, setup settings.Provider) remoteTestViewState {
	state := remoteTestViewState{State: "empty"}
	switch {
	case test.running:
		state.State = "running"
		state.LongText = translator.T("Testing…")
	case test.res.At.IsZero():
	case test.res.Err == nil:
		state.State = "success"
		took := fmt.Sprintf("%.1f", max(test.res.Latency.Seconds(), 0.1))
		state.Text = translator.T("Replied in %s s", took)
		state.LongText = translator.T("Connected, replied in %s s", took)
		state.Tooltip, state.LongTooltip = state.Text, state.LongText
	default:
		state.State = "failure"
		state.Code = llm.Code(test.res.Err)
		if state.Code == "" {
			state.Code = string(asr.KindOf(test.res.Err))
		}
		reason, _ := uitext.ModelErrorTextFor(translator, test.res.Err)
		state.LongText = reason
		if models := test.res.Models; len(models) > 0 {
			if len(models) > 8 {
				models = append(models[:8:8], "…")
			}
			reason = translator.T("The server does not have this model. It has: %s", strings.Join(models, ", "))
			state.LongText = reason
		}
		state.Tooltip = reason + "\n\n" + test.detail
		if llm.Code(test.res.Err) == llm.CodeNoKey {
			state.LongText = translator.T("Paste the service's API key above, then test again.")
		}
		state.Text = translator.T("Failed")
		if state.Code == llm.CodeNetwork && whereTextFor(translator, sv, setup) != translator.T("Remote") {
			// A server on this machine that nothing answers for.
			state.Text = translator.T("Not running")
			state.LongText = translator.T("%s isn’t running", sv.name)
			state.Tooltip = state.LongText + "\n\n" + test.detail
		}
		state.LongTooltip = state.LongText + "\n\n" + test.detail
	}
	return state
}

// whereTextFor is a service's label: on this Mac or PC (a loopback server) or remote.
func whereTextFor(translator *i18n.Translator, sv service, p settings.Provider) string {
	endpoint := strings.TrimSpace(p.Endpoint)
	if endpoint == "" {
		endpoint = sv.endpoint
	}
	if onThisMac(endpoint) {
		return i18n.PlatformFor(translator, "On this Mac", "On this PC")
	}
	return translator.T("Remote")
}

// onThisMac says whether a service's address is a server on this Mac.
func onThisMac(base string) bool {
	parsed, err := url.Parse(base)
	return err == nil && parsed.Host != "" && core.IsLoopback(parsed.Hostname())
}
