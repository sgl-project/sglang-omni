package datadir

import (
	"context"
	"encoding/json"
	"encoding/json/jsontext"
	"errors"
	"reflect"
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
func protectedSettings(ctx context.Context, current, incoming string) ([]byte, error) {
	dst, have, err := librarySettings(ctx, current)
	if err != nil {
		return nil, err
	}
	src, incomingSettings, err := librarySettings(ctx, incoming)
	if err != nil || !incomingSettings && !have {
		return nil, err
	}
	// A Mac with no configured services has no local key whose address needs
	// protecting: the imported services and feature selections are the setup.
	fresh := len(dst.Providers.LLM) == 0 && len(dst.Providers.ASR) == 0
	if !fresh {
		src.Providers = dst.Providers
	}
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
	for a, b := range map[*settings.Feature]settings.Feature{
		&src.Features.Transcribe.Feature: dst.Features.Transcribe.Feature,
		&src.Features.Translate.Feature:  dst.Features.Translate.Feature,
		&src.Features.Rewrite.Feature:    dst.Features.Rewrite.Feature,
		&src.Features.Meeting.Feature:    dst.Features.Meeting.Feature,
	} {
		if !fresh {
			a.ASR, a.LLM = b.ASR, b.LLM
		}
	}
	return json.Marshal(src)
}
