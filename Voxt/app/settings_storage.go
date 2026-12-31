package main

// Settings → Storage (AudioSmith's, for VoxtNew's files): what takes
// room, opening the folders, moving the data folder and the reset tiers.

import (
	"slices"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

type settingsStorageLocalUI struct {
	transferPassword string
	resetAsk         string // the confirmation shown
	libraryKeys      bool
	resetText        string // typed confirmation
	open             string // the row whose part shows: "data", "models", "library"
}

func storageSettings(c *ui.Context, state settingsStorageViewState, actions settingsStorageActions, local *settingsStorageLocalUI, clearHistory func()) {
	t := c.Theme()
	open := func(key, title, dir string) {
		if dir != "" && state.CanOpen && ghostButton(c.Key(key), i18n.T("Open")).Label(i18n.T("Open")+" "+title).Clicked() {
			actions.openStorageFolder(dir)
		}
	}
	transfers, canTransfer := actions.(settingsTransferActions)
	if canTransfer && state.Transfer != nil && state.Transfer.Expanded && state.Transfer.LegacyImport {
		transferSettings(c, state.Transfer, transfers, local)
		return
	}
	for _, notice := range []struct{ key, title, note, action string }{
		{"st-prev", i18n.T("The previous data folder is still there"), state.PreviousPath, i18n.T("Remove it")},
		{"st-failed", i18n.T("The last move failed"), state.FailedMove, i18n.T("Dismiss")},
		{"st-move-error", i18n.T("The data folder can’t move there"), state.MoveError, ""},
	} {
		if notice.note == "" {
			continue
		}
		pageNotice(c, notice.key, noticeWarn, notice.title, notice.note, func() {
			if notice.action != "" && ui.Button(c.Key(notice.key+"-ok"), notice.action).Clicked() {
				if notice.key == "st-prev" {
					actions.removePrevious()
				} else {
					actions.dismissMoveFailure()
				}
			}
		})
	}
	settingGroup(c, i18n.Platform("On this Mac", "On this PC"), func() {
		size, free := i18n.T("Measuring…"), ""
		if state.Report != nil {
			size, free = state.Report.DataSize, i18n.T("%s free on its disk", state.Report.FreeSize)
		}
		settingRowNote(c, "st-space", i18n.T("Space used"), free, func() { caption(c, size) })
		title := i18n.T("Data folder")
		navRow(c, "st-data", title, "", state.DataPath, func() { local.toggle("data") })
		if local.shows("data", title) {
			groupBlock(c, func() {
				ui.Row(c).Gap(px(t, sp2)).Children(func() {
					open("st-open-data", title, state.DataDirectory)
					if ui.Button(c.Key("st-move"), i18n.T("Move…")).Disabled(state.Moving).Clicked() {
						actions.chooseStorageDataFolder()
					}
				})
			})
		}
		recordings := state.RecordingsPath
		if recordings == "" {
			recordings = i18n.T("In the data folder")
		}
		navRow(c, "st-audio", i18n.T("Recordings"), "", recordings, actions.showHistorySettings)
		modelFolderRows(c, state, actions, local, open)
		networkRows(c, state.Network, actions)
	})
	settingGroup(c, i18n.Platform("Another Mac", "Another PC"), func() {
		title := i18n.T("Library")
		navRow(c, "st-library", title, i18n.T("Your settings, history, meetings, dictionary and snippets in one file. Not encrypted"), "", func() { local.toggle("library") })
		if local.shows("library", title) {
			groupBlock(c, func() {
				ui.Row(c).Gap(px(t, sp2)).Children(func() {
					if ui.Button(c.Key("st-export"), i18n.T("Export…")).Label(i18n.T("Export library")).Clicked() {
						local.resetAsk, local.libraryKeys = "export", false
					}
					if ui.Button(c.Key("st-import"), i18n.T("Import…")).Label(i18n.T("Import library")).Clicked() {
						local.resetAsk, local.libraryKeys = "import", false
					}
				})
			})
		}
		if canTransfer && state.Transfer != nil {
			transferSettings(c, state.Transfer, transfers, local)
		}
	})
	settingGroup(c, "", func() {
		clearHistory()
		settingRow(c, "st-reset", i18n.T("Reset Voxt"), i18n.T("The look, all settings, or everything"), func() {
			ui.Button(c.Key("st-reset"), i18n.T("Reset Voxt…")).TextColor(t.Danger).Disabled(state.Erasing).Menu(func(m *ui.Menu) {
				if m.Item(i18n.T("The look")).Chosen() {
					actions.resetLook()
				}
				if m.Item(i18n.T("All settings…")).Chosen() {
					local.resetAsk = "settings"
				}
				if m.Item(i18n.T("Everything…")).Chosen() {
					actions.askErase()
				}
			})
		})
	})
	storageDialogs(c, state, actions, local)
}

// toggle opens or folds the row id's part, one at a time.
func (local *settingsStorageLocalUI) toggle(id string) {
	if local.open == id {
		id = ""
	}
	local.open = id
}

// shows reports whether the part of the row id, named title, is open.
func (local *settingsStorageLocalUI) shows(id, title string) bool {
	return local.open == id && settingsTextMatches(settingsSearchQuery, title)
}

// networkRows are how models are downloaded.
func networkRows(c *ui.Context, state settingsStorageNetworkViewState, actions settingsStorageActions) {
	t := c.Theme()
	pick := func(key, title, note string, options []string, selected int, choose func(int)) {
		settingRowNote(c, key, title, note, func() {
			value := options[selected]
			if ui.Select(c.Key(key+"-select"), &value, options).Label(title).Width(px(t, 200)).Shrink(1).MinWidth(px(t, 140)).Changed() {
				choose(slices.Index(options, value))
			}
		})
	}
	pick("st-proxy", i18n.T("Proxy"), state.ProxyNote, []string{i18n.T("Automatic"), i18n.T("No proxy"), i18n.T("Custom…")}, state.Proxy, actions.setProxyMode)
	pick("st-source", i18n.T("Download models from"), state.SourceNote, state.SourceLabels, state.Source, actions.setDownloadSource)
}

// storageDialogs are the confirmations and the move's progress.
func storageDialogs(c *ui.Context, state settingsStorageViewState, actions settingsStorageActions, local *settingsStorageLocalUI) {
	t := c.Theme()
	open := local.resetAsk == "settings"
	modal(c.Key("st-ask-settings"), &open, func() {
		ui.Text(c, i18n.T("Reset all settings?")).Bold()
		ui.Text(c, i18n.T("Every setting goes back to its default. Your history and dictionary stay.")).Width(px(t, 380))
		ui.Row(c).Gap(px(t, sp2)).Justify(ui.End).Children(func() {
			if ui.Button(c.Key("st-ask-cancel"), i18n.T("Cancel")).AutoFocus().Clicked() {
				local.resetAsk = ""
			}
			if ui.Button(c.Key("st-ask-ok"), i18n.T("Reset settings")).Clicked() {
				local.resetAsk = ""
				actions.resetSettings()
			}
		})
	})
	if !open && local.resetAsk == "settings" {
		local.resetAsk = ""
	}
	exportOpen := local.resetAsk == "export"
	modal(c.Key("st-ask-export"), &exportOpen, func() {
		ui.Text(c, i18n.T("Export library")).Bold()
		ui.Text(c, i18n.T("The file includes your history and meetings. It is not encrypted.")).Width(px(t, 380))
		checkbox(c.Key("st-export-keys"), &local.libraryKeys, i18n.T("Include API keys"))
		if local.libraryKeys {
			ui.Text(c, i18n.T("Anyone with this file can read and use your API keys at your expense. Send it only to your own devices and delete it after import.")).Width(px(t, 380)).TextColor(t.Danger)
		}
		ui.Row(c).Gap(px(t, sp2)).Justify(ui.End).Children(func() {
			if ui.Button(c.Key("st-export-cancel"), i18n.T("Cancel")).AutoFocus().Clicked() {
				exportOpen = false
			}
			if ui.Button(c.Key("st-export-ok"), i18n.T("Choose location…")).Clicked() {
				exportOpen = false
				actions.exportLibrary(local.libraryKeys)
			}
		})
	})
	if !exportOpen && local.resetAsk == "export" {
		local.resetAsk, local.libraryKeys = "", false
	}
	importOpen := local.resetAsk == "import"
	modal(c.Key("st-ask-import"), &importOpen, func() {
		ui.Text(c, i18n.T("Import a library?")).Bold()
		ui.Text(c, i18n.T("Voxt will restart and replace your history, meetings, dictionary, snippets and shared settings. Your current library will stay in the data folder as %s.", state.ImportKeptName)).Width(px(t, 380))
		checkbox(c.Key("st-import-keys"), &local.libraryKeys, i18n.Platform("Add missing API keys to this Mac’s Keychain", "Add missing API keys to this PC’s Credential Manager"))
		if local.libraryKeys {
			ui.Text(c, i18n.T("Only services set up on this device with the same address can receive keys.")).Width(px(t, 380))
		}
		ui.Row(c).Gap(px(t, sp2)).Justify(ui.End).Children(func() {
			if ui.Button(c.Key("st-import-cancel"), i18n.T("Cancel")).AutoFocus().Clicked() {
				importOpen = false
			}
			if ui.Button(c.Key("st-import-ok"), i18n.T("Choose file…")).Clicked() {
				importOpen = false
				actions.importLibrary(local.libraryKeys)
			}
		})
	})
	if !importOpen && local.resetAsk == "import" {
		local.resetAsk, local.libraryKeys = "", false
	}
	eraseDialog(c, state, actions, local)
	modelMoveDialog(c, state, actions)
	moving := state.Moving
	ui.DialogBase(c.Key("st-moving"), &moving, func(backdrop, panel ui.Element) {
		backdrop.Background(ui.RGBA(0, 0, 0, 0.3))
		panel.Width(px(t, 440)).Radius(px(t, radiusCard)).Background(tok(t).PopWindow).Border(hairline, tok(t).PopLine).Padding(px(t, sp5)).Label(i18n.T("Moving the data folder"))
		ui.Column(c).Gap(px(t, 10)).Children(func() {
			ui.Text(c, i18n.T("Moving the data folder")).Bold()
			ui.Text(c, i18n.T("Copying to %s. Once the copy is checked, Voxt restarts to finish the move.", state.MovePath)).FontSize(px(t, fsCaption))
			ui.Progress(c, state.MoveProgress)
			ui.Text(c, state.MoveProgressText).FontSize(px(t, fsCaption)).TextColor(tok(t).Text2)
			ui.Row(c).Justify(ui.End).Children(func() {
				if ui.Button(c.Key("st-move-cancel"), i18n.T("Cancel")).Disabled(!state.CanCancelMove).Clicked() {
					actions.cancelStorageDataMove()
				}
			})
		})
	})
}
