package main

// Settings → SGLive (/settings/sglive): the switch, then what a new user needs
// before the bar can open, in that order.

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

type settingsSGLiveLocalUI struct {
	sgliveShortcut keyRow
}

func sgliveSection(c *ui.Context, state settingsSGLiveViewState, actions settingsSGLiveActions, local *settingsSGLiveLocalUI) {
	t := c.Theme()
	title := i18n.T("Use SGLive")
	settingRowNote(c, "sglive-on-row", title, i18n.T("Say what you want done, and SGLive does it with the mouse and keyboard in your apps. It works on your real screen."), func() {
		if ui.Switch(c.Key("sglive-on"), &state.On).Label(title).Changed() {
			actions.setSGLiveOn(state.On)
		}
	})
	if !state.On {
		return
	}
	ui.Divider(c).Margin(px(t, sp1), 0)
	sgliveModelRows(c, state, actions)
	speech, note, tip := i18n.T("Speech model"), state.Recognizer.Note, ""
	if state.Recognizer.Ready {
		note, tip = state.Recognizer.Name, state.Recognizer.Note
	}
	settingRowNoteTip(c, "sglive-speech-row", speech, tip, note, func() {
		if !state.Recognizer.Ready && ui.Button(c.Key("sglive-speech-open"), i18n.T("Open Speech models")).Clicked() {
			actions.openShortcutFeature(modelsPath)
		}
		if state.Recognizer.Name != "" && ghostButton(c.Key("sglive-speech-change"), i18n.T("Change…")).Clicked() {
			actions.openShortcutFeature("/transcribe")
		}
	})
	sgliveConsent(c, "sglive-screen", i18n.T("What SGLive sends to the model"), state.Screen, actions.allowSGLiveScreen)
	sgliveConsent(c, "sglive-hearing", i18n.T("What SGLive sends to the speech service"), state.Hearing, actions.allowSGLiveHearing)
	ui.Divider(c).Margin(px(t, sp1), 0)
	sgliveKeys(c, state, actions, &local.sgliveShortcut)
	ui.Divider(c).Margin(px(t, sp1), 0)
	sgliveStatus(c, state, actions)
}

func sgliveModelRows(c *ui.Context, state settingsSGLiveViewState, actions settingsSGLiveActions) {
	title := i18n.T("Model")
	settingRowNoteTip(c, "sglive-model-row", title, i18n.T("The list has the models of every service with a saved key in Language models. Your choice does not change the model for text clean-up."), state.Address, func() {
		model := state.Model
		if len(state.Models) > 0 && ui.Select(c.Key("sglive-model"), &model, settingsLanguageLabels(state.Models)).Label(title).Width(px(c.Theme(), 260)).Changed() {
			for _, option := range state.Models {
				if model == option.Label {
					actions.setSGLiveModel(option.Code)
					break
				}
			}
		}
	})
	ui.Row(c).Gap(px(c.Theme(), sp2)).AlignItems(ui.Center).Children(func() {
		text, button := i18n.T("The model must see pictures. When you choose one, and each time SGLive opens, Voxt sends its service one small test picture."), ghostButton
		if len(state.Models) == 0 {
			text, button = i18n.T("No service is ready yet. Add one with its API key, then choose a model here."), ui.Button
		}
		caption(c, text).Grow(1).MinWidth(0)
		if button(c.Key("sglive-service"), i18n.T("Add a service…")).Clicked() {
			actions.openShortcutFeature(remotePath)
		}
	})
	if state.ModelProblem != "" {
		notice(c, "sglive-model-problem", noticeWarn, state.ModelProblem, "", nil, nil)
	}
	check := state.Check
	switch {
	case check == nil:
	case check.Running:
		statusChecking(c, check.Text)
	case !check.Warn:
		notice(c, "sglive-check", noticeOK, check.Text, "", nil, nil)
	default:
		notice(c, "sglive-check", noticeWarn, check.Text, check.Detail, func() {
			if check.Retry && ui.Button(c.Key("retry"), i18n.T("Try again")).Clicked() {
				actions.retryPictureCheck()
			}
		}, nil)
	}
}

// sgliveConsent asks for one consent. What was allowed stays in sight.
func sgliveConsent(c *ui.Context, key, title string, state *sgliveConsentViewState, allow func()) {
	if state == nil {
		return
	}
	t := c.Theme()
	if state.Allowed {
		settingRowNoteTip(c, key, title, state.Text, state.Name+"\n"+state.Address, func() {
			permissionBadge(c, permissionRowViewState{Known: true, Allowed: true, Status: i18n.T("Allowed")})
		})
		return
	}
	ui.Column(c.Key(key)).Gap(px(t, sp1)).Children(func() {
		ui.Text(c, title)
		ui.Column(c).Gap(px(t, sp1)).Padding(px(t, sp2), px(t, sp3)).Radius(px(t, radiusControl)).Background(tok(t).Subtle).Children(func() {
			ui.Row(c).Gap(px(t, sp2)).AlignItems(ui.Center).Children(func() {
				ui.Column(c).Grow(1).MinWidth(0).Children(func() {
					ui.Text(c, state.Name).FontWeight(600).MinWidth(0)
					caption(c, state.Address).MinWidth(0)
				})
				if primaryButton(c.Key("allow"), i18n.T("Allow")).Label(i18n.T("Allow") + ": " + title).Clicked() {
					allow()
				}
			})
			ui.Text(c, state.Text).FontSize(px(t, fsCaption))
		})
	})
}

func sgliveKeys(c *ui.Context, state settingsSGLiveViewState, actions settingsSGLiveActions, row *keyRow) {
	settingRowNoteTip(c, "sglive-keys-row", i18n.T("Shortcut"), i18n.T("Opens SGLive with the microphone on. While SGLive is open, it turns the microphone on or off."), state.KeysNote, func() {
		labels := make([]string, 0, len(state.KeyOptions))
		for _, option := range state.KeyOptions {
			labels = append(labels, option.Label)
		}
		row.sel = state.Keys
		if row.custom {
			row.sel = i18n.T("Custom…")
		}
		if !ui.Select(c.Key("sglive-keys"), &row.sel, labels).Label(i18n.T("Shortcut for SGLive")).Width(px(c.Theme(), 180)).Changed() {
			return
		}
		if row.sel == i18n.T("Custom…") {
			*row = keyRow{custom: true, text: state.Recorder.RawKeys}
			return
		}
		for _, option := range state.KeyOptions {
			if option.Label == row.sel {
				if row.recFocused {
					actions.cancelHotkeyRecord()
				}
				actions.setSGLiveKeys(option.Keys)
				return
			}
		}
	})
	if row.custom {
		keysField(c, row, i18n.T("Custom shortcut for SGLive"), actions.setSGLiveKeys, state.Recorder, actions)
	}
	problemLines(c, state.Problems)
}

func sgliveStatus(c *ui.Context, state settingsSGLiveViewState, actions settingsSGLiveActions) {
	note := state.Status
	if state.Next != "" {
		note = state.Next
	}
	settingRowNoteTip(c, "sglive-open-row", "SGLive", i18n.T("Open shows the bar with the microphone off. Click the microphone on the bar to speak, or type there."), note, func() {
		if state.CanClose {
			if ui.Button(c.Key("sglive-close"), i18n.T("Close")).Label(i18n.T("Close SGLive")).Clicked() {
				actions.closeSGLive()
			}
			return
		}
		label := i18n.T("Open")
		if state.Failed {
			label = i18n.T("Try again")
		}
		if primaryButton(c.Key("sglive-open"), label).Label(i18n.T("Open SGLive")).Disabled(!state.CanOpen).Clicked() {
			actions.openSGLiveBar()
		}
	})
	if state.Problem != "" {
		notice(c, "sglive-problem", noticeWarn, state.Problem, "", nil, nil)
	}
	if p := state.Permission; p != nil {
		settingRow(c, "sglive-permission-"+p.Title, p.Title, "", func() {
			permissionBadge(c, p.Row)
			permissionOpen(c, "open-"+p.Title, p.Row, actions)
		})
	}
	for _, note := range state.Notes {
		caption(c, note).MinWidth(0)
	}
}
