package main

// The SGLive page (/sglive): one button that opens or closes its bar, what is in
// the way, and the little a user has to know. The choices are in its settings.

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

type sglivePageActions interface {
	keyActions
	privacyActions
	navigate(path string)
	noticeAction(action string)
	openSGLiveToSpeak()
	closeSGLive()
}

func sglivePage(c *ui.Context, state *sglivePageViewState, actions sglivePageActions) {
	t := c.Theme()
	topBar(c, "SGLive", i18n.T("Say what you want done, and SGLive does it in your apps"), nil)
	pageScroll(c, "sglive-scroll").Grow(1).MinHeight(0).Children(func() {
		pageColumn(c).Children(func() {
			emptyState(c, icons.LineWaveform, state.Status, state.Hint, func() {
				if state.Problem != "" {
					ui.Column(c).FillWidth().Children(func() { sglivePageProblem(c, state, actions) })
				}
				sglivePageButton(c, state, actions)
			}).Grow(0).Shrink(0)
			settingGroup(c, "", func() {
				settingRowWith(c, "sglive-page-keys", i18n.T("Shortcut"), "", i18n.T("Opens SGLive with the microphone on. While SGLive is open, it turns the microphone on or off."), func() {
					if state.KeysNote != "" {
						caption(c, state.KeysNote)
					}
					problemLines(c, state.KeyProblems)
				}, func() { keyButton(c, state.Key, actions) })
				settingRowNote(c, "sglive-page-stop", i18n.T("Stop"), i18n.T("Esc is the safest way to stop what SGLive is doing."), func() { keycap(c, "Esc") })
				settingRowNote(c, "sglive-page-model", i18n.T("Model"), state.Model, func() {})
				navRow(c, "sglive-page-settings", i18n.T("SGLive settings"), "", "", func() { actions.navigate(sgliveSetupPath) })
			})
			settingGroup(c, i18n.T("What you can say"), func() {
				for _, example := range state.Examples {
					groupBlock(c, func() { ui.Text(c, example).MinWidth(0).Padding(px(t, 2), 0) })
				}
			})
		})
	})
}

func sglivePageProblem(c *ui.Context, state *sglivePageViewState, actions sglivePageActions) {
	notice(c, "sglive-page-problem", noticeWarn, state.Problem, "", func() {
		switch {
		case state.PermissionURL != "":
			if ui.Button(c.Key("permission"), i18n.T("Open System Settings")).Clicked() {
				actions.openPrivacy(c.Services(), state.PermissionURL)
			}
		case state.Fix != nil:
			if ui.Button(c.Key("fix"), state.Fix.Label).Clicked() {
				actions.noticeAction(state.Fix.Action)
			}
		}
	}, nil)
}

// sglivePageButton closes or opens the bar, or leads to what has to be done first.
func sglivePageButton(c *ui.Context, state *sglivePageViewState, actions sglivePageActions) {
	switch {
	case state.CanClose:
		if primaryButton(c.Key("sglive-page-close"), i18n.T("Close SGLive")).Clicked() {
			actions.closeSGLive()
		}
	case state.First != nil:
		if primaryButton(c.Key("sglive-page-first"), state.First.Label).Clicked() {
			actions.noticeAction(state.First.Action)
		}
	default:
		if primaryButton(c.Key("sglive-page-open"), i18n.T("Open SGLive")).Clicked() {
			actions.openSGLiveToSpeak()
		}
	}
}
