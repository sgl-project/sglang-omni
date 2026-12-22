package main

import (
	"strconv"
	"strings"

	"github.com/egoist/mygo/ui"
	"github.com/egoist/mygo/ui/editor"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

func developerBlock(c *ui.Context, d *developerResult, actions tasksActions, tools func()) {
	k := tok(c.Theme())
	c = c.Key(d.task)
	box := ui.Column(c.Key("developer")).MinWidth(0).Gap(9).Padding(12).Background(k.Subtle).Radius(10)
	confirm := ui.Local(box, "confirm", func() string { return "" })
	original := ui.Local(box, "raw", func() bool { return false })
	key := d.task + "\n" + d.folder + "\n" + d.raw
	box.Children(func() {
		ui.Row(c.Key("header")).AlignItems(ui.Center).Gap(6).Children(func() {
			title := d.language
			switch d.kind {
			case "table":
				title = i18n.T("Comparison")
				if len(d.series) > 0 {
					title = d.table[0][1] + "  ·  " + d.table[0][0]
				}
			case "tree":
				title = i18n.T("File tree")
			case "todos":
				title = i18n.T("Checklist")
			case "log":
				title = i18n.T("Diagnostics")
			case "diff":
				title = "Diff   +" + strconv.Itoa(d.added) + "   −" + strconv.Itoa(d.removed)
			case "http":
				title = "HTTP"
			case "shell":
				title = "Shell"
			}
			if title == "" {
				title = i18n.T("Code block")
			}
			ui.Text(c, title).FontWeight(600).FontSize(12).TextColor(k.Text2).Grow(1).MinWidth(0)
			if d.kind == "shell" && linkButton(c.Key("review"), i18n.T("Run…")).Clicked() {
				*confirm = key
			}
			if d.kind == "table" && iconButtonSized(c.Key("csv"), icons.DownloadMinimalistic, i18n.T("Export all rows as CSV"), 24, 14).Clicked() {
				actions.exportTaskTable(d.table)
			}
			if d.kind != "shell" && iconButtonSized(c.Key("raw"), icons.Notes, i18n.T("Toggle original text"), 24, 14).Clicked() {
				*original = !*original
			}
			if tools != nil {
				tools()
			} else if iconButtonSized(c.Key("copy"), icons.Copy, i18n.T("Copy"), 24, 14).Clicked() {
				if d.kind == "table" {
					actions.copyFeatureText(taskTableText(d.table))
				} else {
					actions.copyFeatureText(d.raw)
				}
			}
		})
		if *original && d.kind != "shell" {
			if d.kind == "table" && linkButton(c.Key("md"), i18n.T("Copy Markdown")).Clicked() {
				actions.copyFeatureText(d.raw)
			}
			ui.Text(c, d.raw).Selectable().Font("monospace").FontSize(12).MinWidth(0)
			return
		}
		switch d.kind {
		case "table":
			developerTable(c, d, k)
		case "tree":
			developerTree(c, d, actions)
		case "todos":
			developerTodos(c, d, actions)
		default:
			for i, s := range d.sections {
				developerSection(c.Key(i), d, s, k, actions)
			}
			if d.kind == "shell" && *confirm == key {
				ui.Text(c, i18n.T("Run this command with your account’s permissions in %s?", d.folder)).FontSize(13).TextColor(k.Warning)
				ui.Row(c.Key("confirm")).Gap(8).Children(func() {
					if ui.Button(c.Key("cancel"), i18n.T("Cancel")).Clicked() {
						*confirm = ""
					}
					if primaryButton(c.Key("run"), i18n.T("Run now")).Clicked() {
						*confirm = ""
						actions.runDeveloperCommand(d)
					}
				})
			}
			if d.task != "" {
				for i, loc := range d.locations {
					m := devLocation.FindStringSubmatch(loc)
					if m == nil {
						continue
					}
					label := i18n.T("Open %s · Line %s", m[1], m[2])
					if m[3] != "" {
						label = i18n.T("Open %s · Line %s, column %s", m[1], m[2], m[3])
					}
					b := ui.ButtonBase(c.Key(i+100)).AlignSelf(ui.Start).Justify(ui.Start).Gap(5).Label(label).Tooltip(loc).Padding(3, 0)
					b.Children(func() {
						ui.Icon(c, icons.SquareArrowRightUp.Linear).Size(14, 14).TextColor(k.AccentInk).Shrink(0)
						ui.Text(c, label).FontSize(12.5).MinWidth(0).TextColor(k.AccentInk)
					})
					if b.Clicked() {
						actions.openDeveloperPath(d, loc)
					}
				}
			}
		}
	})
}

func developerSection(c *ui.Context, d *developerResult, s devSection, k *tokens, actions tasksActions) {
	box := ui.Column(c).MinWidth(0).Gap(5)
	palette := editor.DefaultTheme(c.Theme())
	closed := ui.Local(box, "closed", func() bool { return false })
	expanded := ui.Local(box, "expanded", func() bool { return false })
	box.Children(func() {
		if s.title != "" {
			arrow := "⌄  "
			if *closed {
				arrow = "›  "
			}
			if ui.ButtonBase(c.Key("file")).Justify(ui.Start).Label(s.title).Children(func() { ui.Text(c, arrow+s.title).FontSize(12).MinWidth(0).TextColor(k.AccentInk) }).Clicked() {
				*closed = !*closed
			}
			if *closed {
				return
			}
		}
		text := s.text
		lines := strings.Count(text, "\n") + 1
		if lines > 12 && !*expanded {
			text = strings.Join(strings.Split(text, "\n")[:10], "\n")
		}
		if d.kind == "json" && s.text != "" && (strings.HasPrefix(s.text, "{") || strings.HasPrefix(s.text, "[")) {
			developerJSON(c, d, s.text, k, palette, actions, *expanded, lines > 12)
		} else {
			if d.task != "" && d.kind == "log" {
				for _, loc := range d.locations {
					text = strings.Replace(text, "\n"+loc+": ", "\n", 1)
					text = strings.TrimPrefix(text, loc+": ")
				}
			}
			ui.RichText(c, developerSpans(text, d.language, d.kind, k, palette)...).Font("monospace").FontSize(12.5).MinWidth(0).Selectable().Label(text)
		}
		if lines > 12 {
			label := i18n.T("Show all %d lines", lines)
			if *expanded {
				label = i18n.T("Show less")
			}
			if linkButton(c.Key("more"), label).Clicked() {
				*expanded = !*expanded
			}
		}
	})
}

func developerSpans(text, lang, kind string, k *tokens, palette *editor.Theme) []ui.Span {
	l := editor.LanguageNamed(lang)
	var state uint64
	var parts []ui.Span
	var tokens []editor.Token
	for i, line := range strings.Split(text, "\n") {
		if i > 0 {
			parts = append(parts, ui.Span{Text: "\n"})
		}
		if kind == "log" || strings.HasPrefix(line, "HTTP/") {
			color := k.Text

			if devError.MatchString(line) || devLocation.MatchString(line) {
				color = k.Danger
			}
			if strings.HasPrefix(line, "HTTP/") {
				color = k.AccentInk
				if _, status, _ := strings.Cut(line, " "); strings.HasPrefix(status, "4") || strings.HasPrefix(status, "5") {
					color = k.Danger
				}
			}
			parts = append(parts, ui.Span{Text: line, Color: color})
			continue
		}
		pos := 0
		if l != nil && l.Tokenizer != nil {
			tokens, state = l.Tokenizer.Tokenize(line, state, tokens[:0])
			for _, t := range tokens {
				if t.End <= pos || t.End > len(line) {
					continue
				}
				color := palette.TokenColor(t.Kind)
				if t.Kind == editor.TokenText {
					color = k.Text
				}
				if kind == "shell" && pos == 0 {
					color = palette.TokenColor(editor.TokenFunction)
				} else if kind == "shell" && strings.HasPrefix(line[pos:t.End], "-") {
					color = palette.TokenColor(editor.TokenProperty)
				}
				parts = append(parts, ui.Span{Text: line[pos:t.End], Color: color})
				pos = t.End
				if len(parts) > 3000 {
					return []ui.Span{{Text: text}}
				}
			}
		}
		if pos < len(line) {
			parts = append(parts, ui.Span{Text: line[pos:], Color: k.Text})
		}
	}
	return parts
}

func developerJSON(c *ui.Context, d *developerResult, text string, k *tokens, palette *editor.Theme, actions tasksActions, expanded, long bool) {
	lines := strings.Split(text, "\n")
	if len(lines) > 160 {
		if long && !expanded {
			lines = lines[:10]
		}
		ui.RichText(c, developerSpans(strings.Join(lines, "\n"), d.language, d.kind, k, palette)...).Font("monospace").FontSize(12).Selectable()
		return
	}
	for i := 0; i < len(lines); i++ {
		if long && !expanded && i >= 10 {
			break
		}
		line := lines[i]
		trim := strings.TrimSpace(line)
		depth := (len(line) - len(strings.TrimLeft(line, " "))) / 2
		row := ui.Row(c.Key(i)).AlignItems(ui.Center).Gap(4).Padding(0, 0, 0, float32(min(depth, 6))*10).MinWidth(0)
		closed := ui.Local(row, "fold", func() bool { return false })
		end := i
		if strings.HasSuffix(trim, "{") || strings.HasSuffix(trim, "[") {
			for end < len(lines)-1 {
				end++
				if len(lines[end])-len(strings.TrimLeft(lines[end], " ")) == depth*2 {
					break
				}
			}
		}
		row.Children(func() {
			if end != i {
				glyph := "⌄"
				if *closed {
					glyph = "›"
				}
				if linkButton(c.Key("fold"), glyph).Label(i18n.T("Fold or expand line %d", i+1)).Clicked() {
					*closed = !*closed
				}
				if *closed {
					trim += " … " + strings.TrimSpace(lines[end])
				}
			}
			ui.RichText(c, developerSpans(trim, d.language, d.kind, k, palette)...).Font("monospace").FontSize(12).Selectable().Grow(1).MinWidth(0).Label(trim)
			if !strings.HasPrefix(trim, "}") && !strings.HasPrefix(trim, "]") && iconButtonSized(c.Key("field"), icons.Copy, i18n.T("Copy line %d", i+1), 22, 12).Clicked() {
				actions.copyFeatureText(strings.TrimSuffix(strings.TrimSpace(strings.Join(lines[i:end+1], "\n")), ","))
			}
		})
		if *closed {
			i = end
		}
	}
}
