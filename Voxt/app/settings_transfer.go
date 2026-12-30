package main

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

func (local *settingsStorageLocalUI) clearTransferPassword() {
	local.transferPassword = ""
}

func transferSettings(c *ui.Context, s *settingsTransferViewState, actions settingsTransferActions, local *settingsStorageLocalUI) {
	t := c.Theme()
	// Entering a review (including undo) can hide a partially typed file
	// password without submitting it. Do not restore it on the next visit.
	if s == nil || !s.Expanded || s.Review || s.RetryStop {
		local.clearTransferPassword()
	}
	if s == nil || !s.Expanded {
		note := i18n.T("Encrypted with a password. History and API keys stay on each computer")
		if s != nil && s.Status != "" {
			note = s.Status
		}
		navRow(c, "xf-row", i18n.T("Settings for another computer"), note, "", func() { actions.manageTransfer(settingsTransferIntent{Op: "open"}) })
		return
	}
	title := i18n.T("Cross-device settings")
	if s.LegacyImport {
		title = i18n.T("Import older settings")
	}
	groupTitle(c, title, nil)
	send := func(op, key, value string) {
		actions.manageTransfer(settingsTransferIntent{Op: op, Key: key, Value: value})
	}
	withPassword := func(op string) {
		password := local.transferPassword
		local.clearTransferPassword()
		actions.manageTransfer(settingsTransferIntent{Op: op, Password: password})
	}
	ui.Row(c).AlignItems(ui.Center).Gap(px(t, sp2)).Children(func() {
		if s.Busy {
			ui.Spinner(c)
		}
		label := caption(c, s.Status).Grow(1).MinWidth(0)
		if s.Warning {
			label.TextColor(tok(t).Warning)
		}
		if ghostButton(c.Key("xf-close"), i18n.T("Close")).Disabled(s.Busy).Clicked() {
			local.clearTransferPassword()
			send("close", "", "")
		}
	})
	if s.RetryStop {
		if ui.Button(c.Key("xf-retry-stop"), i18n.T("Retry turning off sync")).Disabled(s.Busy).Clicked() {
			send("stop", "", "")
		}
		return
	}
	if s.Last != "" {
		caption(c, s.Last)
	}
	if s.Review {
		transferPreview(c, s, actions)
		return
	}
	if s.LegacyImport {
		if s.NeedsPassword {
			settingGroup(c, "", func() {
				settingRow(c, "xf-password-row", i18n.T("Settings file password"), i18n.T("Enter the password for this older settings file."), func() {
					ui.TextInput(c.Key("xf-password"), &local.transferPassword).Password().Label(i18n.T("Settings file password")).Placeholder(i18n.T("Enter a password")).Width(px(t, 210))
				})
			})
		}
		op := "import-unencrypted"
		if s.NeedsPassword {
			op = "import"
		}
		if ui.Button(c.Key("xf-import"), i18n.T("Import settings…")).Disabled(s.Busy || (s.NeedsPassword && local.transferPassword == "")).Clicked() {
			withPassword(op)
		}
	} else {
		caption(c, i18n.T("Choose what to share. Microphones, credentials, privacy, recordings and history stay on each device."))
		ui.Row(c).Gap(px(t, sp3)).Wrap().Children(func() {
			for _, v := range s.Sections {
				checked := v.Checked
				if checkbox(c.Key("xf-section-"+v.Key), &checked, v.Title).Disabled(s.Busy || s.Enabled).Changed() {
					send("toggle", v.Key, "")
				}
			}
		})
		if !s.Selected {
			caption(c, i18n.T("Select at least one category.")).TextColor(tok(t).Warning)
		}
		settingGroup(c, "", func() {
			settingRow(c, "xf-password-row", i18n.T("Transfer password"), i18n.T("Use 8 to 1024 bytes. Automatic sync saves the password in the system credential store."), func() {
				ui.TextInput(c.Key("xf-password"), &local.transferPassword).Password().Label(i18n.T("Transfer password")).Placeholder(i18n.T("Enter a password")).Width(px(t, 210))
			})
			settingRowNote(c, "xf-manual", i18n.T("Settings file"), i18n.T("Enter a password to export or open an encrypted .voxtsettings file."), func() {
				if ui.Button(c.Key("xf-export"), i18n.T("Export settings…")).Disabled(s.Busy || !s.Selected).Clicked() {
					withPassword("export")
				}
				if ui.Button(c.Key("xf-import"), i18n.T("Import settings…")).Disabled(s.Busy || !s.Selected).Clicked() {
					withPassword("import")
				}
			})
			settingRowNote(c, "xf-unencrypted", i18n.T("Unencrypted files"), i18n.T("Leave the password blank to read an older settings file or a .voxtlibrary backup. Only open files you trust."), func() {
				if ui.Button(c.Key("xf-unencrypted-import"), i18n.T("Import unencrypted…")).Disabled(s.Busy || !s.Selected || local.transferPassword != "").Clicked() {
					send("import-unencrypted", "", "")
				}
			})
		})
		transferSync(c, s, send, withPassword, local)
	}
	if ui.Button(c.Key("xf-history"), i18n.T("Version history")).Disabled(s.Busy).Clicked() {
		send("history", "", "")
	}
	if len(s.History) > 0 {
		caption(c, i18n.T("Local restore points, up to 10 versions"))
		for _, v := range s.History {
			ui.Row(c.Key("xf-history-" + v.Key)).AlignItems(ui.Center).Children(func() {
				ui.Text(c, v.Title).Grow(1)
				if ui.Button(c.Key("xf-restore-"+v.Key), i18n.T("Review undo")).Disabled(s.Busy || !s.Selected).Clicked() {
					send("restore", v.Key, "")
				}
			})
		}
	}
}

// transferSync sets up, reviews and turns off sync through a shared folder.
func transferSync(c *ui.Context, s *settingsTransferViewState, send func(op, key, value string), withPassword func(op string), local *settingsStorageLocalUI) {
	t := c.Theme()
	settingGroup(c, i18n.T("Encrypted folder sync"), func() {
		settingRowNote(c, "xf-folder", i18n.T("Sync folder"), s.Folder, func() {
			if ui.Button(c.Key("xf-choose"), i18n.T("Choose folder…")).Disabled(s.Enabled || s.Busy).Clicked() {
				send("folder", "", "")
			}
		})
		settingRowNote(c, "xf-mode-row", i18n.T("Sync direction"), i18n.T("Send only never changes this device. Receive only never publishes a file."), func() {
			mode := s.Mode
			if ui.Select(c.Key("xf-mode"), &mode, s.Modes).Label(i18n.T("Sync direction")).Disabled(s.Busy || s.Enabled).Width(px(t, 180)).Changed() {
				send("mode", "", mode)
			}
		})
	})
	caption(c, i18n.T("Choose the same cloud folder and password on both devices. Changes sync after three seconds while Voxt runs."))
	ui.Row(c).Wrap().Gap(px(t, sp2)).AlignItems(ui.Center).Children(func() {
		if s.Enabled {
			if ui.Button(c.Key("xf-stop"), i18n.T("Turn off sync")).Disabled(s.Busy).Clicked() {
				send("stop", "", "")
			}
		} else if ui.Button(c.Key("xf-enable"), i18n.T("Set up automatic sync")).Disabled(s.Busy || s.Folder == "" || !s.Selected).Clicked() {
			withPassword("enable")
		}
		if ui.Button(c.Key("xf-sync"), i18n.T("Review sync")).Disabled(s.Busy || s.Folder == "" || !s.Selected).Clicked() {
			if s.Enabled {
				// The active pairing already has a credential. Never send an
				// unrelated password typed for a one-time file to the watcher.
				local.clearTransferPassword()
				send("sync", "", "")
			} else {
				withPassword("sync")
			}
		}
	})
	if s.Device != "" {
		caption(c, s.Device)
	}
	for _, dev := range s.Devices {
		allowed := dev.Checked
		if checkbox(c.Key("xf-device-"+dev.Key), &allowed, dev.Title).Disabled(s.Busy).Changed() {
			send("device", dev.Key, "")
		}
	}
	if len(s.Devices) > 0 {
		caption(c, i18n.T("Uncheck a device to ignore its file here. This does not revoke access to the shared folder."))
	}
}

func transferPreview(c *ui.Context, s *settingsTransferViewState, actions settingsTransferActions) {
	t := c.Theme()
	send := func(op, key, value string) {
		actions.manageTransfer(settingsTransferIntent{Op: op, Key: key, Value: value})
	}
	ui.Text(c, s.Source).Bold()
	caption(c, s.Summary)
	if s.Shared != "" {
		caption(c, s.Shared)
	}
	if s.Bulk {
		ui.Row(c).Gap(px(t, sp2)).Wrap().Children(func() {
			if ui.Button(c.Key("xf-local-all"), i18n.T("Keep local for all remaining conflicts")).Disabled(s.Busy).Clicked() {
				send("local-all", "", "")
			}
			if ui.Button(c.Key("xf-remote-all"), i18n.T("Use incoming for all remaining conflicts")).Disabled(s.Busy).Clicked() {
				send("remote-all", "", "")
			}
		})
	}
	if len(s.Profiles) > 1 {
		profile := s.Profile
		if ui.Select(c.Key("xf-profile"), &profile, s.Profiles).Width(px(t, 260)).Label(i18n.T("Source dictionary")).Disabled(s.Busy).Changed() {
			send("profile", "", profile)
		}
	}
	if len(s.Changes) > 0 {
		ui.Row(c).Gap(px(t, sp2)).Wrap().AlignItems(ui.Center).Children(func() {
			if ui.Button(c.Key("xf-prev"), i18n.T("Previous")).Disabled(s.Busy || !s.Previous).Clicked() {
				send("prev", "", "")
			}
			caption(c, s.Page)
			if ui.Button(c.Key("xf-next"), i18n.T("Next")).Disabled(s.Busy || !s.Next).Clicked() {
				send("next", "", "")
			}
		})
	}
	for _, change := range s.Changes {
		card(c.Key("xf-change-" + change.Key)).Gap(px(t, sp1)).Children(func() {
			ui.Text(c, change.Title).Bold()
			caption(c, change.Status)
			if change.Current != "" {
				caption(c, i18n.T("On this device: %s", change.Current))
			}
			if change.Incoming != "" {
				caption(c, i18n.T("Incoming: %s", change.Incoming))
			}
			if change.Note != "" {
				caption(c, change.Note).TextColor(tok(t).Warning)
			}
			if change.Conflict || change.Choice != "" {
				ui.Row(c).Gap(px(t, sp2)).Wrap().Children(func() {
					if ui.Button(c.Key("xf-local-"+change.Key), i18n.T("Keep local")).Disabled(s.Busy || change.Choice == "local").Clicked() {
						send("local", change.Key, "")
					}
					if ui.Button(c.Key("xf-remote-"+change.Key), i18n.T("Use incoming")).Disabled(s.Busy || change.Choice == "remote").Clicked() {
						send("remote", change.Key, "")
					}
				})
			}
			if change.Approve {
				ui.Text(c, change.Endpoint)
				if ui.Button(c.Key("xf-approve-"+change.Key), i18n.T("Approve this address")).Disabled(s.Busy).Clicked() {
					send("approve", change.Key, change.Endpoint)
				}
			}
			for _, name := range change.Unmapped {
				target := ""
				if len(s.Apps) > 0 {
					ui.Text(c, i18n.T("Match %s to a local app", name))
					if ui.Select(c.Key("xf-map-"+change.Key+"-"+name), &target, s.Apps).Width(px(t, 300)).Label(name).Disabled(s.Busy).Changed() {
						send("map", name, target)
					}
				} else if ui.Button(c.Key("xf-scan-"+change.Key+"-"+name), i18n.T("Find local apps")).Disabled(s.Busy).Clicked() {
					send("scan", "", "")
				}
			}
		})
	}
	caption(c, i18n.T("A local restore point is created before any change. Skipped items remain unchanged."))
	ui.Row(c).Wrap().Gap(px(t, sp2)).AlignItems(ui.Center).Children(func() {
		if ui.Button(c.Key("xf-cancel"), i18n.T("Cancel")).Disabled(s.Busy).Clicked() {
			send("cancel", "", "")
		}
		if ui.Button(c.Key("xf-confirm"), s.Confirm).Disabled(s.Busy || !s.CanApply).Clicked() {
			send("confirm", "", "")
		}
	})
}
