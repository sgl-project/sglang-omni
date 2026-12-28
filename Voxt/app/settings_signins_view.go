package main

// Settings → Tasks: the sign-ins that the task browser keeps.

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

func signInSettings(c *ui.Context, setup *taskComputerSetup, actions settingsTasksActions) {
	note := i18n.T("None. When a task needs you to sign in, you can choose to be remembered.")
	if setup != nil && len(setup.SignIns) > 0 {
		note = i18n.T("Tasks can use these without a window. Forgetting removes the sign-in from this Mac. It does not sign you out on the site.")
	}
	settingRowNoteTip(c, "tasks-sign-ins", i18n.T("Saved sign-ins"), i18n.T("Each site has a Chrome profile of its own on this Mac, apart from your own browser. Voxt cannot tell which account is active in it."), note, func() {})
	if setup == nil {
		return
	}
	for _, site := range setup.SignIns {
		settingRowNote(c, "tasks-sign-in-"+site.Name, site.Hosts, site.Note, func() {
			if ghostButton(c.Key("forget"), i18n.T("Forget")).Label(i18n.T("Forget the sign-in for %s", site.Hosts)).Clicked() {
				actions.forgetTaskSignIn(site.Name)
			}
		})
	}
}
