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
			if ask.OpenPage && cardCapsule(c.Key("allow-page"), i18n.T("Open and read"), true) {
				actions.allowTaskReads(task, ask.ID)
			}
			if ask.OfferSite && cardCapsule(c.Key("allow-site"), i18n.T("Allow this site for this turn"), true) {
				actions.allowTaskSite(task, ask.ID)
			}
			if ask.OfferReads && cardCapsule(c.Key("allow-reads"), i18n.T("Allow reads for this turn"), true) {
				actions.allowTaskReads(task, ask.ID)
			}
			if ask.Reusable && cardCapsule(c.Key("allow-file"), i18n.T("This file for this turn"), true) {
				actions.allowTaskFile(task, ask.ID, false)
			}
			if ask.ForFolder && cardCapsule(c.Key("allow-folder"), i18n.T("This folder for this turn"), true) {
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
		label := cmp.Or(ask.Confirm, i18n.T("Allow once"))
		danger := ask.Warning != "" && ask.Mail == nil // with no limits: the colour of what cannot be undone
		var allow ui.Element
		if danger {
			allow = recordButton(c.Key("allow"), "").Label(label).Disabled(ask.Checking)
			allow.Children(func() { keyedLabel(c, label, "⌘⏎", keys && ask.Confirm == "") })
		} else {
			allow = cardButton(c.Key("allow"), label, !ask.Checking, true, func(ink ui.Color) {
				keyedLabel(c, label, "⌘⏎", keys && ask.Confirm == "", ink)
			})
		}
		no := i18n.T("Don't allow")
		if ask.SignIn {
			no = i18n.T("Cancel")
		}
		deny := cardButton(c.Key("deny"), no, true, false, func(ink ui.Color) {
			keyedLabel(c, no, "Esc", keys, ink)
		})
		switch {
		case deny.Clicked() || keys && c.Shortcut(0, ui.KeyEscape):
			actions.replyTask(task, ask.ID, false)
		case !ask.Checking && (allow.Clicked() || ask.Confirm == "" && keys && c.Shortcut(ui.Cmd, ui.KeyEnter)):
			actions.replyTask(task, ask.ID, true)
		}
	})
}
