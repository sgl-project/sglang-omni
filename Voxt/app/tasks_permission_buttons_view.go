package main

import (
	"cmp"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// taskPermissionButtons are a request's Don't allow and Allow once. With
// the keyboard ⌘⏎ allows and Esc refuses; Enter alone does nothing, so a
// slip of the hand allows nothing.
func taskPermissionButtons(c *ui.Context, task string, ask *taskAskViewState, actions tasksActions, keys bool) {
	if ask.OpenPage || ask.OfferSite || ask.OfferReads || ask.Reusable {
		ui.Row(c.Key("scope-" + ask.ID)).Gap(8).Shrink(0).Children(func() {
			ui.Spacer(c)
			if ask.OpenPage && ui.Button(c.Key("allow-page"), i18n.T("Open and read")).Clicked() {
				actions.allowTaskReads(task, ask.ID)
			}
			if ask.OfferSite && ui.Button(c.Key("allow-site"), i18n.T("Allow this site for this turn")).Clicked() {
				actions.allowTaskSite(task, ask.ID)
			}
			if ask.OfferReads && ui.Button(c.Key("allow-reads"), i18n.T("Allow reads for this turn")).Clicked() {
				actions.allowTaskReads(task, ask.ID)
			}
			if ask.Reusable && ui.Button(c.Key("allow-file"), i18n.T("This file for this turn")).Clicked() {
				actions.allowTaskFile(task, ask.ID, false)
			}
			if ask.ForFolder && ui.Button(c.Key("allow-folder"), i18n.T("This folder for this turn")).Clicked() {
				actions.allowTaskFile(task, ask.ID, true)
			}
		})
	}
	ui.Row(c.Key("buttons-" + ask.ID)).Gap(8).AlignItems(ui.Center).Shrink(0).Children(func() {
		if ask.Mail != nil {
			ui.Text(c, i18n.T("Allowing sends immediately.")).FontSize(12).TextColor(tok(c.Theme()).Danger).MinWidth(0).Grow(1)
		} else {
			ui.Spacer(c)
		}
		strong := primaryButton
		if ask.Warning != "" && ask.Mail == nil {
			strong = recordButton // with no limits: the colour of what cannot be undone
		}
		label := cmp.Or(ask.Confirm, i18n.T("Allow once"))
		allow := strong(c.Key("allow"), "").Label(label).Disabled(ask.Checking)
		allow.Children(func() { keyedLabel(c, label, "⌘⏎", keys && ask.Confirm == "") })
		no := i18n.T("Don't allow")
		if ask.MailLogin {
			no = i18n.T("Cancel")
		}
		deny := ui.Button(c.Key("deny"), "").Label(no)
		deny.Children(func() { keyedLabel(c, no, "Esc", keys) })
		switch {
		case deny.Clicked() || keys && c.Shortcut(0, ui.KeyEscape):
			actions.replyTask(task, ask.ID, false)
		case !ask.Checking && (allow.Clicked() || ask.Confirm == "" && keys && c.Shortcut(ui.Cmd, ui.KeyEnter)):
			actions.replyTask(task, ask.ID, true)
		}
	})
}
