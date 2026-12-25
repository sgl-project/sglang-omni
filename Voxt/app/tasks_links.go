package main

import (
	"net/url"
	"strings"
	"unicode"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// Keep the original text selectable. Only the web address inside surrounding
// punctuation (including Markdown parentheses) gets link actions.
func nextTaskLink(text string) (int, int) {
	for offset := 0; offset < len(text); {
		i := strings.Index(text[offset:], "://")
		if i < 0 {
			break
		}
		i += offset
		offset = i + 3
		start := i
		for start > 0 && (text[start-1] >= 'a' && text[start-1] <= 'z' || text[start-1] >= 'A' && text[start-1] <= 'Z') {
			start--
		}
		scheme := text[start:i]
		if !strings.EqualFold(scheme, "https") && !strings.EqualFold(scheme, "http") {
			continue
		}
		end := len(text)
		depth := 0
		for j, r := range text[offset:] {
			if r == '(' {
				depth++
			}
			if r == ')' {
				depth--
			}
			if depth < 0 || unicode.IsSpace(r) || unicode.IsControl(r) || strings.ContainsRune("<>\"'`\\，。；：！？、（）【】《》“”‘’", r) {
				end = offset + j
				break
			}
		}
		raw := strings.TrimRight(text[start:end], ".,;:!?")
		u, err := url.Parse(raw)
		if err == nil && u.Hostname() != "" && u.User == nil {
			return start, start + len(raw)
		}
		offset = end
	}
	return 0, 0
}

func taskReplyText(c *ui.Context, text string, actions tasksActions) ui.Element {
	start, end := nextTaskLink(text)
	if end == 0 {
		return ui.Text(c, text).Selectable()
	}
	return ui.RichText(c).Selectable().Children(func() {
		for end != 0 {
			if start != 0 {
				ui.Text(c, text[:start])
			}
			address := text[start:end]
			ui.Link(c, address, address).Tooltip(i18n.T("Right-click to copy link")).ContextMenu(func(m *ui.Menu) {
				if m.Item(i18n.T("Copy link")).Chosen() {
					actions.copyFeatureText(address)
				}
			})
			text = text[end:]
			start, end = nextTaskLink(text)
		}
		if text != "" {
			ui.Text(c, text)
		}
	})
}
