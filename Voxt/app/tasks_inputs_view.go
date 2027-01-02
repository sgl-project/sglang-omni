package main

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

func taskInputsRow(c *ui.Context, v taskInputView, actions tasksActions, sending bool) {
	if v.Loading {
		cardNote(c, i18n.T("Adding files…"))
	}
	if v.Pending != "" {
		ui.Column(c.Key("folder-confirm")).Gap(5).Shrink(0).Children(func() {
			cardNote(c, i18n.T("Allow Vocode to read and change files in this folder for this task?"))
			ui.Text(c, v.Pending).FontSize(12).SingleLine().Ellipsis("…").Tooltip(v.Pending)
			ui.Row(c).Gap(8).Children(func() {
				ui.Spacer(c)
				if cardCapsule(c.Key("deny"), i18n.T("Don’t allow"), !sending) {
					actions.resolveDraftFolder(false)
				}
				if cardPrimary(c.Key("allow"), i18n.T("Allow for this task"), !sending) {
					actions.resolveDraftFolder(true)
				}
			})
		})
	}
	row := func(c *ui.Context, f taskInputRow) {
		ui.Row(c).Height(34).Gap(6).AlignItems(ui.Center).Children(func() {
			if f.Thumb != nil {
				ui.Image(c, f.Thumb).Size(30, 30).Fit(ui.Cover).Radius(5).Shrink(0)
			}
			truncText(c, f.Name).FontSize(12).Tooltip(f.Path).Grow(1).MinWidth(0)
			if iconButton(c.Key("remove"), icons.Close, i18n.T("Take it out")).Disabled(sending).Clicked() {
				actions.removeTaskInput(f.Path)
			}
		})
	}
	if v.Folder != "" {
		ui.Row(c.Key("grant")).Gap(5).AlignItems(ui.Center).Children(func() {
			truncText(c, v.Folder).FontSize(12).TextColor(tok(c.Theme()).Text2).Tooltip(v.Folder)
			taskGrantStatus(c, v.Folder, actions, sending)
		})
	}
	if len(v.Files) > 0 {
		ui.Scroll(c.Key("attachments")).Height(float32(min(len(v.Files), 3) * 36)).Shrink(0).Children(func() {
			ui.Column(c).Gap(2).Children(func() {
				for i, f := range v.Files {
					row(c.Key(i), f)
				}
			})
		})
	}
}

func taskGrantStatus(c *ui.Context, path string, actions tasksActions, sending bool) {
	ui.Text(c, i18n.T("Folder authorized")).FontSize(11).TextColor(tok(c.Theme()).Text3).SingleLine().Shrink(0).Tooltip(path)
	if cardIconButton(c.Key("remove-grant"), i18n.T("Take it out"), i18n.T("Take it out"), icons.Close, !sending) {
		actions.removeTaskInput(path)
	}
}

// The shortcut preview has no tab strip or history. Its editor, file
// permissions and send path are shared with the full task card.
func quickTaskView(c *ui.Context, state *taskPanelViewState, actions taskPanelActions, local *tasksLocalUI) {
	d := state.Draft
	if state.Focused && (c.Shortcut(0, ui.KeyEscape) || c.Shortcut(ui.Cmd, ui.KeyW)) {
		actions.toggleTaskPanelAfterFrame()
	}
	ui.Row(c.Key("quick-head")).Gap(6).Shrink(0).AlignItems(ui.Center).Children(func() {
		voiceModeTile(c, tasksIcon, i18n.T("Vocode"))
		ui.Text(c, i18n.T("Vocode")).FontSize(12).FontWeight(600).Shrink(0)
		ui.Spacer(c)
		if iconButton(c.Key("choose"), icons.FolderOpen, i18n.T("Choose a folder…")).Disabled(d.Sending || d.Inputs.Blocked).Clicked() {
			actions.pickDraftFolder()
		}
		truncText(c, d.Folder).FontSize(11).TextColor(tok(c.Theme()).Text2).Tooltip(d.Folder).MaxWidth(210)
		if d.Inputs.Folder != "" {
			taskGrantStatus(c, d.Inputs.Folder, actions, d.Sending)
			ui.Box(c).Width(1).Height(12).Background(ovCardRule(c)).Shrink(0)
		}
		if cardIconButton(c.Key("close"), i18n.T("Close"), "Esc", icons.Close, true) {
			actions.toggleTaskPanelAfterFrame()
		}
	})
	d.Folder, d.Inputs.Folder = "", ""
	local.draftFocused = taskDraftField(c, &d, i18n.T("What should it do?"), actions, local, func() { taskFollowUpControls(c, &d, actions, local.draft) })
}
