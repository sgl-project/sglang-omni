package datadir

import (
	"context"
	"encoding/json"
	"encoding/json/jsontext"
	"errors"
	"reflect"
	"slices"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
)

// Read a complete document without accepting an ambiguous version or a
// future schema. A foreign library must never silently rebind a local key.
func librarySettings(ctx context.Context, path string) (settings.Settings, bool, error) {
	raw, err := sqlitestore.LibrarySettings(ctx, path)
	if err != nil || len(raw) == 0 {
		return settings.Defaults(), false, err
	}
	var root map[string]json.RawMessage
	if !jsontext.Value(raw).IsValid() || json.Unmarshal(raw, &root) != nil || root == nil {
		return settings.Settings{}, false, errors.New("invalid library settings")
	}
	known := false
	t := reflect.TypeFor[settings.Settings]()
	for k, v := range root {
		for i := range t.NumField() {
			name, _, _ := strings.Cut(t.Field(i).Tag.Get("json"), ",")
			if !strings.EqualFold(name, k) {
				continue
			}
			known = true
			if k != name {
				return settings.Settings{}, false, errors.New("noncanonical library preference")
			}
			if k == "version" {
				var version int
				if json.Unmarshal(v, &version) != nil || version < 1 || version > settings.Version {
					return settings.Settings{}, false, errors.New("unsupported settings version in library")
				}
			}
		}
	}
	s, err := settings.Migrate(raw)
	return s, known, err
}

// Restore history, dictionaries, snippets and portable preferences. Full
// restore is a different entry point from the selective importer, but
// it must respect the same device, privacy and network trust boundaries.
func protectedSettings(ctx context.Context, current, incoming string, hasKey func(account string) bool) ([]byte, error) {
	dst, have, err := librarySettings(ctx, current)
	if err != nil {
		return nil, err
	}
	src, incomingSettings, err := librarySettings(ctx, incoming)
	if err != nil || !incomingSettings && !have {
		return nil, err
	}
	// Merge services with the selective importer's Keychain rules. A local
	// setup keeps its address. An old key for a service not set up here must
	// not be sent to the file's custom address: an empty endpoint resolves to
	// the service's official address, or leaves a custom service incomplete.
	hasProvider := func(list []settings.Provider, id string) bool {
		return slices.ContainsFunc(list, func(p settings.Provider) bool { return p.ID == id })
	}
	merged := settings.Settings{Providers: dst.Providers, Features: dst.Features}
	settings.PortableOf(src).ApplyKeys(&merged, func(account string) bool {
		if hasKey != nil && hasKey(account) {
			return true
		}
		kind, id, ok := strings.Cut(account, ".")
		if !ok {
			return false
		}
		list := dst.Providers.ASR
		if kind == "llm" {
			list = dst.Providers.LLM
		} else if kind != "asr" {
			return false
		}
		return hasProvider(list, id)
	})
	src.Providers = merged.Providers
	fresh := len(dst.Providers.LLM) == 0 && len(dst.Providers.ASR) == 0
	src.Network = dst.Network
	src.Privacy = dst.Privacy
	src.Audio = dst.Audio
	src.History = dst.History
	src.Updates = dst.Updates
	src.Family = dst.Family
	src.Models = dst.Models
	src.Tuning = dst.Tuning
	src.Setup = dst.Setup
	src.AppEnhancement.Browsers = dst.AppEnhancement.Browsers
	src.Dictionary.Learn = dst.Dictionary.Learn
	src.General.LaunchAtLogin = dst.General.LaunchAtLogin
	src.General.HideDock = dst.General.HideDock
	src.General.MenuBar = dst.General.MenuBar
	src.General.CloseToTray = dst.General.CloseToTray
	src.Features.Meeting.AutoStart = dst.Features.Meeting.AutoStart
	src.Features.Meeting.NoDetect = dst.Features.Meeting.NoDetect
	src.Features.Meeting.HideFromSharing = dst.Features.Meeting.HideFromSharing
	src.Features.Meeting.PowerSaving = dst.Features.Meeting.PowerSaving
	src.Features.Meeting.PowerSavingLiveOnly = dst.Features.Meeting.PowerSavingLiveOnly
	src.Features.Meeting.PowerSavingModel = dst.Features.Meeting.PowerSavingModel
	src.Features.Translate.Fallback = dst.Features.Translate.Fallback
	if !fresh {
		// A fresh Mac takes the file's feature selections. Otherwise a valid
		// local choice stays; an empty choice, or one whose provider is absent,
		// takes the file's choice when that provider is available after merging.
		for a, b := range map[*settings.Feature]settings.Feature{
			&src.Features.Transcribe.Feature: merged.Features.Transcribe.Feature,
			&src.Features.Translate.Feature:  merged.Features.Translate.Feature,
			&src.Features.Rewrite.Feature:    merged.Features.Rewrite.Feature,
			&src.Features.Meeting.Feature:    merged.Features.Meeting.Feature,
		} {
			a.ASR, a.LLM = b.ASR, b.LLM
		}
		for a, b := range map[*settings.Feature]settings.Feature{
			&src.Features.Transcribe.Feature: dst.Features.Transcribe.Feature,
			&src.Features.Translate.Feature:  dst.Features.Translate.Feature,
			&src.Features.Rewrite.Feature:    dst.Features.Rewrite.Feature,
			&src.Features.Meeting.Feature:    dst.Features.Meeting.Feature,
		} {
			if b.ASR != "" && hasProvider(merged.Providers.ASR, b.ASR) {
				a.ASR = b.ASR
			}
			if b.LLM != "" && hasProvider(merged.Providers.LLM, b.LLM) {
				a.LLM = b.LLM
			}
		}
	}
	return json.Marshal(src)
}
