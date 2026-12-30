package main

// Settings → Permissions (/settings/permissions): what macOS lets
// VoxtNew do, why each permission matters, and how to grant it. The
// helper, which records and posts keys, reads and asks for them
// (permissions.*): macOS checks its permissions against the app, so they
// are VoxtNew's. Speech Recognition is System dictation's, which the
// helper runs too. Before the helper is ready they are read here
// (internal/permission). The section reads
// them again when it opens and when VoxtNew comes to the front. Browser addresses are read through Accessibility only, so
// there is no Automation permission to ask for.

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

type permissionsActions interface {
	askRequired()
	requestPermission(which string)
	openVoxtPrivacy(url string)
	privacyActions
}

type privacyActions interface {
	openPrivacy(services permissionServices, url string)
}

// permissionsSettings is the Permissions section of the settings dialog.
func permissionsSettings(c *ui.Context, state permissionsViewState, actions permissionsActions) {
	permissionRows(c, state, actions, settingRow)
}

// permissionRows lists the permissions, each a row made by row.
func permissionRows(c *ui.Context, state permissionsViewState, actions permissionsActions, row func(c *ui.Context, key, title, desc string, control func())) {
	if state.AskRequired {
		pageNotice(c, "perm-ask", noticeWarn, i18n.T("Voxt needs two permissions"), i18n.T("One to hear you, one to type for you"), func() {
			if ui.Button(c.Key("perm-ask-required"), i18n.T("Allow…")).Label(i18n.T("Ask for the required permissions")).Clicked() {
				actions.askRequired()
			}
		})
	}
	settingGroup(c, i18n.T("Needed"), func() {
		row(c, "perm-mic", i18n.T("Microphone"), i18n.T("To hear you"), func() {
			permissionBadge(c, state.Microphone)
			permissionOpen(c, "perm-mic-open", state.Microphone, actions)
		})
		row(c, "perm-access", i18n.T("Accessibility"), i18n.T("To type, read selected text and use single-key shortcuts"), func() {
			permissionBadge(c, state.Accessibility)
			if state.Accessibility.Open && permissionOpenButton(c.Key("perm-access-open")) {
				actions.openVoxtPrivacy(state.Accessibility.SettingsURL)
			}
		})
	})
	settingGroup(c, i18n.T("For some features"), func() {
		row(c, "perm-system-audio", i18n.T("System audio recording"), i18n.Platform("Meetings, to hear the other side", "Meetings, to hear the other side. Windows needs no permission"), func() {
			// macOS has no public read for this permission.
			permissionBadge(c, state.SystemAudio)
			if state.SystemAudio.Ask {
				if ghostButton(c.Key("perm-system-audio-ask"), i18n.T("Allow…")).Clicked() {
					actions.requestPermission(state.SystemAudio.PermissionID)
				}
			}
			permissionOpen(c, "perm-system-audio-open", state.SystemAudio, actions)
		})
		if screen := state.ScreenRecording; screen != nil {
			row(c, "perm-screen", i18n.T("Screen recording"), i18n.T("Only to send a screenshot with a request"), func() {
				permissionBadge(c, *screen)
				if screen.Ask {
					if ghostButton(c.Key("perm-screen-ask"), i18n.T("Allow…")).Clicked() {
						actions.requestPermission(screen.PermissionID)
						actions.openPrivacy(c.Services(), screen.SettingsURL)
					}
				}
			})
		}
		if state.SpeechHidden {
			return
		}
		row(c, "perm-speech", i18n.T("Speech recognition"), i18n.T("Only for Mac dictation"), func() {
			permissionBadge(c, state.SpeechRecognition)
			if state.SpeechRecognition.Ask {
				if ghostButton(c.Key("perm-speech-ask"), i18n.T("Allow…")).Clicked() {
					actions.requestPermission(state.SpeechRecognition.PermissionID)
				}
			}
			permissionOpen(c, "perm-speech-open", state.SpeechRecognition, actions)
		})
	})
}

// permissionBadge is a permission's state in its row.
func permissionBadge(c *ui.Context, permission permissionRowViewState) {
	t := c.Theme()
	if permission.Checking {
		statusChecking(c, permission.Status)
	} else if !permission.Known {
		statusMark(c, icons.InfoCircle, tok(t).Text2, permission.Status).Tooltip(permission.Tip)
	} else if permission.Allowed {
		statusMark(c, icons.CheckCircle, t.Success, permission.Status)
	} else {
		statusMark(c, icons.DangerTriangle, t.Warning, permission.Status)
	}
}

// permissionOpen is the button to a permission's pane in System Settings.
func permissionOpen(c *ui.Context, key string, permission permissionRowViewState, actions privacyActions) {
	if permission.Open && permissionOpenButton(c.Key(key)) {
		actions.openPrivacy(c.Services(), permission.SettingsURL)
	}
}

func permissionOpenButton(c *ui.Context) bool {
	return ghostIconButton(c, icons.SquareArrowRightUp, i18n.T("Open System Settings")).Label(i18n.T("Open System Settings")).Clicked()
}
