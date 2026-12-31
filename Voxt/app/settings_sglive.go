package main

// Settings → SGLive (/settings/sglive): the switch, then what a new user needs
// before the bar can open, in that order.

import (
	"slices"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

func sgliveSection(c *ui.Context, state settingsSGLiveViewState, actions settingsSGLiveActions) {
	settingGroup(c, "", func() {
		title := i18n.T("Use SGLive")
		settingRowNote(c, "sglive-on-row", title, i18n.T("Say what you want done, and SGLive does it with the mouse and keyboard in your apps. It works on your real screen."), func() {
			if toggle(c.Key("sglive-on"), &state.On).Label(title).Changed() {
				actions.setSGLiveOn(state.On)
			}
		})
	})
	if !state.On {
		return
	}
	settingGroup(c, i18n.T("Models"), func() { sgliveModels(c, state, actions) })
	settingGroup(c, "", func() {
		sgliveConsent(c, "sglive-screen", i18n.T("What SGLive sends to the model"), state.Screen, actions.allowSGLiveScreen)
		sgliveConsent(c, "sglive-hearing", i18n.T("What SGLive sends to the speech service"), state.Hearing, actions.allowSGLiveHearing)
	})
	settingGroup(c, "", func() {
		settingRowWith(c, "sglive-keys-row", i18n.T("Shortcut"), "", state.KeysDo, func() {
			if state.KeysNote != "" {
				caption(c, state.KeysNote)
			}
			problemLines(c, state.Problems)
		}, func() { keyButton(c, state.Key, actions) })
		settingRowWith(c, "sglive-stop-row", i18n.T("Stop"), "", i18n.T("Stops what SGLive is doing, or cancels what it asks you. It can be the same as the shortcut that opens SGLive."),
			func() { problemLines(c, state.StopProblems) }, func() { keyButton(c, state.StopKey, actions) })
		title := i18n.T("Larger floating bar")
		settingRowNote(c, "sglive-large-bar-row", title, i18n.T("Use larger text, buttons and captions the next time you open SGLive."), func() {
			if toggle(c.Key("sglive-large-bar"), &state.LargeBar).Label(title).Changed() {
				actions.setSGLiveLargeBar(state.LargeBar)
			}
		})
		sgliveStatus(c, state, actions)
	})
	settingGroup(c, i18n.T("Vocode"), func() {
		sglivePolish(c, state, actions)
		sgliveApproveAll(c, state, actions)
		sgliveSteps(c, state, actions)
	})
}

func sglivePolish(c *ui.Context, state settingsSGLiveViewState, actions settingsSGLiveActions) {
	title := i18n.T("Polish what you say to SGLive")
	settingRowWith(c, "sglive-polish-row", title, "", i18n.T("What you say goes through the text clean-up of Transcribe, and SGLive shows and uses the result. A task can start a moment later. Stop does not wait. A change closes SGLive."), func() {
		if state.PolishProblem != "" {
			warnLine(c, state.PolishProblem)
		}
	}, func() {
		if toggle(c.Key("sglive-polish"), &state.Polish).Label(title).Changed() {
			actions.setSGLivePolish(state.Polish)
		}
	})
}

func sgliveApproveAll(c *ui.Context, state settingsSGLiveViewState, actions settingsSGLiveActions) {
	title := i18n.T("Ask only about money and permanent deletion")
	settingRowNote(c, "sglive-approve-all-row", title, i18n.T("SGLive then no longer asks when it is not sure, such as before a message or on a screen that it cannot read. It can also miss a payment or a deletion. Permissions and passwords stay with you. A change closes SGLive."), func() {
		if toggle(c.Key("sglive-approve-all"), &state.ApproveAll).Label(title).Changed() {
			actions.setSGLiveApproveAll(state.ApproveAll)
		}
	})
}

func sgliveSteps(c *ui.Context, state settingsSGLiveViewState, actions settingsSGLiveActions) {
	title := i18n.T("Most steps in one task")
	settingRow(c, "sglive-steps-row", title, i18n.T("At the limit, the task stops. A change closes SGLive."), func() {
		labels := make([]string, len(sgliveStepChoices))
		for i, steps := range sgliveStepChoices {
			labels[i] = i18n.T("%d steps", steps)
		}
		chosen := i18n.T("%d steps", state.Steps)
		if ui.Select(c.Key("sglive-steps"), &chosen, labels).Label(title).Width(px(c.Theme(), 140)).Changed() {
			actions.setSGLiveSteps(sgliveStepChoices[slices.Index(labels, chosen)])
		}
	})
}

func sgliveModels(c *ui.Context, state settingsSGLiveViewState, actions settingsSGLiveActions) {
	title, note := i18n.T("Model"), i18n.T("The model must see pictures. When you choose one, and each time SGLive opens, Voxt sends its service one small test picture.")
	if len(state.Models) == 0 {
		note = i18n.Platform("No LLM service is ready that SGLive can use. Add one with an API key and an https address, or a server on this Mac. ChatGPT sign-in does not work here.",
			"No LLM service is ready that SGLive can use. Add one with an API key and an https address, or a server on this PC. ChatGPT sign-in does not work here.")
	}
	if state.Address != "" {
		note = state.Address + "\n" + note
	}
	settingRowWith(c, "sglive-model-row", title, i18n.T("The list has the models of the LLM services that SGLive can use. Your choice does not change the model for text clean-up."), note, func() {
		if state.ModelProblem != "" {
			warnLine(c, state.ModelProblem)
		}
		sgliveCheck(c, state.Check, actions)
	}, func() {
		model := state.Model
		if len(state.Models) > 0 && ui.Select(c.Key("sglive-model"), &model, settingsLanguageLabels(state.Models)).Label(title).Width(px(c.Theme(), 260)).Changed() {
			actions.setSGLiveModel(settingsLanguageCode(model, state.Models))
		}
	})
	navRow(c, "sglive-service", i18n.T("Add an LLM…"), "", "", func() { actions.navigate(remotePath) })
	if state.SpeechProblem != "" {
		settingRowNote(c, "sglive-speech-row", i18n.T("Speech model"), state.SpeechProblem, func() {
			if ui.Button(c.Key("sglive-speech-open"), i18n.T("Open Models")).Clicked() {
				actions.navigate(modelsPath)
			}
		})
	}
}

func sgliveCheck(c *ui.Context, check *sgliveCheckViewState, actions settingsSGLiveActions) {
	switch {
	case check == nil:
	case check.Running:
		statusChecking(c, check.Text)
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
	settingRowNote(c, key, title, state.Name+"\n"+state.Address+"\n"+state.Text, func() {
		if state.Allowed {
			permissionBadge(c, permissionRowViewState{Known: true, Allowed: true, Status: i18n.T("Allowed")})
		} else if ui.Button(c.Key("allow"), i18n.T("Allow")).Label(i18n.T("Allow") + ": " + title).Clicked() {
			allow()
		}
	})
}

func sgliveStatus(c *ui.Context, state settingsSGLiveViewState, actions settingsSGLiveActions) {
	note := state.Status
	if state.Next != "" {
		note = state.Next
	}
	settingRowWith(c, "sglive-open-row", "SGLive", "", i18n.T("Open shows the bar with the microphone off. Click the microphone on the bar to speak, or type there."), func() {
		caption(c, note)
		if state.Problem != "" {
			warnLine(c, state.Problem)
		}
	}, func() {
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
	if p := state.Permission; p != nil {
		settingRow(c, "sglive-permission", p.Title, "", func() {
			permissionBadge(c, p.Row)
			permissionOpen(c, "sglive-permission-open", p.Row, actions)
		})
	}
}
