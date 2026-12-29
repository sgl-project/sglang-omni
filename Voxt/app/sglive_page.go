package main

// The SGLive page (/sglive): one button that opens or closes its bar, what is in
// the way, and the little a user has to know. The choices are in its settings.

import (
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

// sglivePressSettles is longer than the usual double click: its second click must not
// press the button that took the place of the first.
const sglivePressSettles = 700 * time.Millisecond

// sglivePageMain is the main button of the page, and since when it is that one.
type sglivePageMain struct {
	name  string
	since time.Time
}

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
	page := pageScroll(c, "sglive-scroll").Grow(1).MinHeight(0)
	main := ui.Local(page, "main", func() sglivePageMain { return sglivePageMain{} })
	page.Children(func() {
		pageColumn(c).Children(func() {
			emptyState(c, icons.Soundwave, state.Status, state.Hint, func() {
				if state.Problem != "" {
					ui.Column(c).FillWidth().Children(func() { sglivePageProblem(c, state, actions) })
				}
				sglivePageButton(c, state, actions, main)
			}).Grow(0).Shrink(0)
			settingGroup(c, "", func() {
				settingRowWith(c, "sglive-page-keys", i18n.T("Shortcut"), "", state.KeysDo, func() {
					if state.KeysNote != "" {
						caption(c, state.KeysNote)
					}
					problemLines(c, state.KeyProblems)
				}, func() { keyButton(c, state.Key, actions) })
				settingRowWith(c, "sglive-page-stop", i18n.T("Stop"), "", i18n.T("%s is the safest way to stop what SGLive is doing.", state.StopKeys),
					func() { problemLines(c, state.StopProblems) }, func() { keyButton(c, state.StopKey, actions) })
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
		case sglivePageWaits(state): // the main button leads there
		case state.PermissionURL != "":
			if ui.Button(c.Key("permission"), i18n.Platform("Open System Settings", "Open Windows Settings")).Clicked() {
				actions.openPrivacy(c.Services(), state.PermissionURL)
			}
		case state.Fix != nil:
			if ui.Button(c.Key("fix"), state.Fix.Label).Clicked() {
				actions.noticeAction(state.Fix.Action)
			}
		}
	}, nil)
}

// sglivePageWaits: SGLive starts by itself once the user allows it.
func sglivePageWaits(state *sglivePageViewState) bool {
	return state.CanClose && state.PermissionURL != ""
}

// sglivePageButton closes or opens the bar, or leads to what has to be done first.
func sglivePageButton(c *ui.Context, state *sglivePageViewState, actions sglivePageActions, main *sglivePageMain) {
	name, label, act := "open", i18n.T("Open SGLive"), actions.openSGLiveToSpeak
	switch {
	case sglivePageWaits(state):
		name, label, act = "permission", i18n.Platform("Open System Settings", "Open Windows Settings"), func() { actions.openPrivacy(c.Services(), state.PermissionURL) }
	case state.CanClose:
		name, label, act = "close", i18n.T("Close SGLive"), actions.closeSGLive
	case state.First != nil:
		name, label, act = "first", state.First.Label, func() { actions.noticeAction(state.First.Action) }
	}
	if main.name == "" {
		main.name = name // a page just opened works at once
	}
	if main.name != name {
		*main = sglivePageMain{name: name, since: c.Now()}
	}
	settled := c.Now().Sub(main.since) >= sglivePressSettles
	ui.Row(c).Gap(px(c.Theme(), sp2)).Children(func() {
		if sglivePageWaits(state) && ui.Button(c.Key("sglive-page-cancel"), i18n.T("Close SGLive")).Clicked() && settled {
			actions.closeSGLive()
		}
		if primaryButton(c.Key("sglive-page-"+name), label).Clicked() && settled {
			act()
		}
	})
}
