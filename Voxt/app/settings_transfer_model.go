package main

import (
	"errors"
	"slices"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
	"github.com/sgl-project/sglang-omni/Voxt/internal/transfer"
)

func transferError(err error) string {
	switch {
	case errors.Is(err, transfer.ErrConflict):
		return i18n.T("Choose which version to keep for each conflict.")
	case errors.Is(err, transfer.ErrFolder):
		return i18n.T("Choose an available sync folder separate from the Voxt data folder.")
	case errors.Is(err, transfer.ErrPassword):
		return i18n.T("Check the password or the file. An encrypted file needs at least 8 password bytes.")
	case errors.Is(err, transfer.ErrUnencrypted):
		return i18n.T("This file is not encrypted. Only use Import unencrypted if you trust its source.")
	case errors.Is(err, transfer.ErrStale), errors.Is(err, sqlitestore.ErrChanged):
		return i18n.T("The data changed. Open a fresh preview before applying.")
	case errors.Is(err, transfer.ErrBusy):
		return i18n.T("Another transfer is in progress. Try again shortly.")
	case errors.Is(err, transfer.ErrLegacyUndo):
		return i18n.T("This older restore point cannot be undone safely. No changes were made.")
	case errors.Is(err, transfer.ErrRecoveryKey):
		return i18n.T("Cannot open the local recovery key. Check this user’s VoxtRecovery folder and permissions.")
	case errors.Is(err, transfer.ErrFork):
		return i18n.T("A conflicting device file was found. Keep both copies and check the cloud folder.")
	case errors.Is(err, transfer.ErrProfile):
		return i18n.T("Choose one source dictionary for this device.")
	default:
		return i18n.T("Settings transfer failed. %v", err)
	}
}

func transferSection(id string) string {
	switch id {
	case transfer.Prompts:
		return i18n.T("Prompts and speech context")
	case transfer.Preferences:
		return i18n.T("Languages and text cleanup")
	case transfer.Dictionary:
		return i18n.T("Personal dictionaries")
	case transfer.Rules:
		return i18n.T("App and website rules")
	case transfer.Snippets:
		return i18n.T("Text snippets")
	case transfer.Appearance:
		return i18n.T("Interface preferences")
	case transfer.Services:
		return i18n.T("Services without keys")
	case transfer.Models:
		return i18n.T("Model choices")
	case transfer.Shortcuts:
		return i18n.T("Shortcut mappings")
	case "history":
		return i18n.T("Version history")
	}
	return id
}

func transferModeLabel(mode string) string {
	switch mode {
	case transfer.Send:
		return i18n.T("Send only")
	case transfer.Receive:
		return i18n.T("Receive only")
	default:
		return i18n.T("Two-way sync")
	}
}

func transferActionLabel(action string) string {
	switch action {
	case transfer.Add:
		return i18n.T("Add")
	case transfer.Update:
		return i18n.T("Update setting")
	case transfer.Remove:
		return i18n.T("Delete")
	case transfer.Keep:
		return i18n.T("Keep local")
	case transfer.Merge:
		return i18n.T("Merge")
	case transfer.Skip:
		return i18n.T("Skipped")
	case transfer.Conflict:
		return i18n.T("Conflict")
	}
	return ""
}

// transferAppLabel is an app in the menu that matches one from another device.
func transferAppLabel(name, id string) string { return i18n.T("%s (%s)", name, id) }

func transferReason(s string) string {
	name, rest, _ := strings.Cut(s, " ")
	switch name {
	case "edited-later":
		return i18n.T("Kept because this item changed later or is in use.")
	case "ambiguous-name", "name-taken":
		return i18n.T("More than one item has this name. Rename one to continue.")
	case "requires-newer-version", "newer-cleanup":
		return i18n.T("This device needs a newer version for this setting.")
	case "model-not-ready", "keep-local-model":
		return i18n.T("The local model selection was kept. Install or configure the model on this device first.")
	case "model-mapped":
		return i18n.T("Matched to %s", rest)
	case "map-apps":
		return i18n.T("Waiting for a local app match: %s", strings.ReplaceAll(rest, " · ", i18n.T(", ")))
	case "local-auto-key":
		return i18n.T("This rule sends a key automatically. Review it on this device first.")
	case "credential-bound", "check-endpoint-on-restore":
		return i18n.T("The current key cannot be used at a different address. Reconfigure the service locally.")
	case "confirm-endpoint":
		return i18n.T("Approve the new address separately. No connection test will run.")
	case "setup-required":
		return i18n.T("Complete the service setup locally. Keys are never imported.")
	case "shortcut-conflict", "invalid-shortcuts":
		return i18n.T("The shortcuts conflict or are reserved. Existing bindings were kept.")
	case "keys-kept":
		return i18n.T("Rebind unsupported shortcuts on this device: %s", rest)
	case "alias-limit":
		return i18n.T("Too many aliases to merge without dropping one.")
	case "delete-vs-edit":
		return i18n.T("One device deleted this item and the other edited it.")
	case "dictionary-not-empty":
		return i18n.T("Keep at least one dictionary. Move remaining entries before deleting a group.")
	case "different-notes":
		return i18n.T("The same term has different notes.")
	case "different-status":
		return i18n.T("This term is enabled on only one device.")
	case "unmatched-dictionary", "unmatched-term", "invalid-term":
		return i18n.T("Check the term and its dictionary.")
	case "single-dictionary":
		return i18n.T("Merge into the existing dictionary.")
	case "different-prompt", "different-rule", "different-snippet", "concurrent-edit":
		return i18n.T("Both versions contain changes.")
	case "manual-only":
		return i18n.T("Change this setting on the device itself.")
	}
	return ""
}

func transferLabel(c transfer.Change) string {
	switch c.Label {
	case "features.rewrite.prompt":
		return i18n.T("Rewrite prompt")
	case "features.transcribe.prompt":
		return i18n.T("Transcription prompt")
	case "features.translate.prompt":
		return i18n.T("Translation prompt")
	case "features.meeting.prompt":
		return i18n.T("Meeting summary prompt")
	case "dictionary.speechContext":
		return i18n.T("Speech context")
	case "general.mainLanguage":
		return i18n.T("Main language")
	case "general.otherLanguages":
		return i18n.T("Other languages")
	case "features.translate.target":
		return i18n.T("Translation target")
	}
	return c.Label
}

func (a *app) transferViewState() *settingsTransferViewState {
	x := &a.transferUI
	if !x.expanded && !x.config.Enabled && x.status == "" && x.draft == nil {
		return nil
	}
	s := &settingsTransferViewState{Expanded: x.expanded, Busy: x.busy, Warning: x.warning, Enabled: x.config.Enabled, Status: x.status,
		LegacyImport: x.legacyPath != "", NeedsPassword: x.needsPassword,
		RetryStop: x.stopPending, Last: x.last, Folder: x.config.Folder, Mode: transferModeLabel(x.config.Mode), Selected: len(x.config.Sections) > 0}
	if s.Status == "" {
		if s.Enabled {
			s.Status = i18n.T("Encrypted sync is on.")
		} else {
			s.Status = i18n.T("Automatic sync is off.")
		}
	}
	if !x.expanded {
		return s
	}
	for _, m := range []string{transfer.Both, transfer.Send, transfer.Receive} {
		s.Modes = append(s.Modes, transferModeLabel(m))
	}
	for _, section := range transfer.Sections {
		s.Sections = append(s.Sections, transferToggleView{section, transferSection(section), slices.Contains(x.config.Sections, section)})
	}
	for _, v := range x.history {
		s.History = append(s.History, transferToggleView{Key: v.ID, Title: v.Created.Local().Format("2006-01-02 15:04:05")})
	}
	if x.device != "" {
		s.Device = i18n.T("This device: %.8s", x.device)
	}
	for _, d := range x.devices {
		s.Devices = append(s.Devices, transferToggleView{d.ID, i18n.T("%s %.8s, revision %d", d.Platform, d.ID, d.Revision), !slices.Contains(x.config.Ignored, d.ID)})
	}
	if x.draft == nil {
		return s
	}
	d := x.draft
	s.Review = true
	s.CanApply = d.valid
	s.Confirm = i18n.T("Apply settings")
	switch d.kind {
	case "restore":
		s.Confirm = i18n.T("Undo selected changes")
		s.Source = s.Confirm
		for _, point := range s.History {
			if point.Key == d.id {
				s.Source = i18n.T("Undo selected changes from %s", point.Title)
				break
			}
		}
	case "import":
		s.Source = i18n.T("%s from %s, settings v%d, database v%d", d.file, d.document.SourcePlatform, d.document.SettingsVersion, d.document.DatabaseVersion)
		if d.unencrypted {
			s.Source = i18n.T("Unencrypted file: %s", s.Source)
		}
		if slices.Contains(d.options.Sections, transfer.Dictionary) {
			s.Profiles = append([]string{i18n.T("All dictionaries")}, d.document.ProfileNames()...)
			s.Profile = d.options.Profile
			if s.Profile == "" {
				s.Profile = s.Profiles[0]
			}
		}
	case "sync", "enable":
		s.IsSync = true
		s.Source = i18n.T("%s: %s", s.Mode, s.Folder)
		s.Confirm = i18n.T("Sync now")
		if d.kind == "enable" {
			s.Confirm = i18n.T("Turn on sync")
		}
	}
	for _, info := range a.aeCatalog.apps {
		if info.BundleID != "" && info.Name != "" {
			s.Apps = append(s.Apps, transferAppLabel(info.Name, info.BundleID))
		}
	}
	slices.Sort(s.Apps)
	p := d.plan
	s.Summary = i18n.T("Add %d, update %d, merge %d, delete %d, skip %d, conflicts %d", p.Count(transfer.Add), p.Count(transfer.Update), p.Count(transfer.Merge), p.Count(transfer.Remove), p.Count(transfer.Skip), p.Count(transfer.Conflict))
	s.Bulk = p.Count(transfer.Conflict) > 1
	if s.IsSync && x.config.Mode != transfer.Receive {
		s.Shared = i18n.T("Shared snapshot: %d items, %d deletion markers", d.sync.Shared, d.sync.Deletions)
	} else if d.kind == "import" && d.document.ExcludedServices > 0 {
		s.Shared = i18n.T("%d services stayed on the source device.", d.document.ExcludedServices)
	}
	total := len(p.Changes)
	page := min(x.page, max(0, (total-1)/transferPageSize))
	start := page * transferPageSize
	stop := min(start+transferPageSize, total)
	s.Page = i18n.T("%d–%d of %d", start+1, stop, total)
	s.Previous = page > 0
	s.Next = stop < total
	for _, c := range p.Changes[start:stop] {
		v := transferChangeView{Key: c.Key, Title: transferLabel(c), Status: i18n.T("%s: %s", transferSection(c.Section), transferActionLabel(c.Action)),
			Note: transferReason(c.Reason), Current: c.Current, Incoming: c.Incoming, Choice: d.options.Choices[c.Key], Conflict: c.Action == transfer.Conflict,
			Approve: c.Reason == "confirm-endpoint", Endpoint: c.Endpoint}
		if _, names, ok := strings.Cut(c.Reason, "map-apps "); ok {
			v.Unmapped = strings.Split(names, " · ")
		}
		s.Changes = append(s.Changes, v)
	}
	return s
}
