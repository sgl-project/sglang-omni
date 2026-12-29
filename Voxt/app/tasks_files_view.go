package main

import (
	"cmp"
	"runtime"
	"strings"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

func taskFilesBlock(c *ui.Context, task *taskViewState, actions tasksActions) {
	k := tok(c.Theme())
	if len(task.Files) > 0 {
		group := ui.Column(c.Key("files")).Gap(2)
		group.Children(func() {
			n := len(task.Files)
			ui.Row(c).Gap(6).AlignItems(ui.Center).Children(func() {
				label := i18n.N(n, "%d file changed", "%d files changed", n)
				if task.report != "" {
					label += " · " + task.report
				}
				ui.Text(c, label).FontSize(12).TextColor(k.Text2).Grow(1).MinWidth(0).SingleLine().Ellipsis("…").Tooltip(label)
				if linkButton(c.Key("folder"), i18n.T("Open project folder")).Clicked() {
					actions.showTaskFolder(task.ID)
				}
			})
			for i, file := range task.Files {
				if i == taskFilesMax {
					ui.Text(c, i18n.T("+%d", n-taskFilesMax)).FontSize(12).TextColor(k.Text2)
					break
				}
				row := ui.ButtonBase(c.Key("file-"+file.Path)).Justify(ui.Start).Padding(4, 6).Radius(6).Label(file.Path)
				if row.Hovered() {
					row.Background(k.Text3.Alpha(0.14))
				}
				path := cmp.Or(file.To, file.Path)
				canOpen := file.Kind != "deleted" && !task.finderOnly[path]

				video := canOpen && task.videos[path] != ""
				if video {
					row.Radius(12).Padding(9).Border(1, k.Line).Background(k.Subtle).Gap(10).AlignItems(ui.Center)
				}
				row.Children(func() {
					if video {
						bitmap, loading := actions.taskLocalCover(task.ID, path)
						if task.documents[path] && bitmap == nil {
							if loading {
								ui.Text(c, i18n.T("Loading thumbnail…")).FontSize(11).TextColor(k.Text2)
							} else if iconButtonSized(c.Key("doc"), icons.Notes, i18n.T("Load thumbnail"), 28, 18).Clicked() {
								actions.loadTaskLocalCover(task.ID, path)
							}
						} else if task.documents[path] {
							ui.Image(c.Key("document"), bitmap).Size(92, 64).Fit(ui.Contain).Radius(6)
						} else {
							taskVideoFace(c.Key("thumb"), bitmap, k, false, loading, func() { actions.loadTaskLocalCover(task.ID, path) })
						}
						ui.Column(c).MinWidth(0).Grow(1).Gap(4).Children(func() {
							name := path[strings.LastIndex(path, "/")+1:]
							ui.Text(c, name).FontSize(14).FontWeight(600).TextColor(k.Text).SingleLine().Ellipsis("…").MinWidth(0)
							ui.Text(c, task.videos[path]).FontSize(12).TextColor(k.Text2).SingleLine().Ellipsis("…").MinWidth(0).Tooltip(task.videos[path])
							ui.Text(c, taskFileKind(file.Kind)).FontSize(11).TextColor(k.Text2)
						})
						if iconButtonSized(c.Key("copy-video"), icons.Copy, i18n.T("Copy path"), 26, 15).Clicked() {
							actions.copyTaskFilePath(task.ID, path, false)
						}
						return
					}

					ui.Row(c).Gap(8).AlignItems(ui.Center).Grow(1).MinWidth(0).Children(func() {
						ui.Icon(c, icons.Notes.Linear).Size(14, 14).TextColor(k.Text2).Shrink(0)
						name := file.Path
						if file.To != "" {
							name += " → " + file.To
						}
						ui.Text(c, name).FontSize(12.5).SingleLine().Ellipsis("…").Grow(1).MinWidth(0)
						ui.Text(c, taskFileKind(file.Kind)).FontSize(11).TextColor(k.Text2).Padding(1, 6).Radius(5).Background(k.Text3.Alpha(0.14)).Shrink(0)
					})
				})
				deleted := file.Kind == "deleted"
				// A Windows preview never launches a document on a single click.
				single := task.documents[path] && runtime.GOOS == "darwin"
				if canOpen && !single {
					row.Tooltip(i18n.T("Double-click to open"))
					if row.DoubleClicked() || row.Shortcut(ui.Cmd, ui.KeyO) {
						actions.openTaskFile(task.ID, path)
					}
				}
				if canOpen && single && (row.Clicked() || row.Shortcut(ui.Cmd, ui.KeyO)) {
					actions.openTaskFile(task.ID, path)
				}
				row.ContextMenu(func(m *ui.Menu) {
					if !deleted {
						if canOpen && m.Item(i18n.T("Open")).Chosen() {
							actions.openTaskFile(task.ID, path)
						}
						if m.Item(i18n.Platform("Show in Finder", "Show in File Explorer")).Chosen() {
							actions.showTaskFile(task.ID, path)
						}
						m.Separator()
					}
					if m.Item(i18n.T("Copy path")).Chosen() {
						actions.copyTaskFilePath(task.ID, path, false)
					}
					if m.Item(i18n.T("Copy file name")).Chosen() {
						actions.copyTaskFilePath(task.ID, path, true)
					}
				})
			}
		})
	}
}

// taskFilesMax is how many changed files the card lists.
const taskFilesMax = 6

// taskFileKind says what happened to a file, in a word.
func taskFileKind(kind string) string {
	switch kind {
	case "new":
		return i18n.T("New file")
	case "moved":
		return i18n.T("Moved")
	case "deleted":
		return i18n.T("Deleted")
	}
	return i18n.T("Changed")
}
