package main

import (
	"slices"
	"strconv"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// Numbers refer to the open task tabs, in the order seen before speaking.
// Never reinterpret a number after a tab was closed or replaced.
func (a *app) captureTaskVoiceTabs() {
	a.panel.voiceTabs = slices.Clone(a.panel.ids)
}

// Only complete navigation commands spoken into a task card are local.
// A matched command must never be forwarded to the model, even on failure.
func (a *app) taskVoiceSwitch(from, speech string) bool {
	words := strings.ToLower(strings.TrimRight(strings.TrimSpace(speech), ".。!！"))
	compact := strings.ReplaceAll(words, " ", "")
	list := false
	delta, ordinal := 0, 0
	name := ""
	switch compact {
	case "显示任务列表", "打开任务列表", "列出所有任务", "列出任务", "showtasks", "listtasks", "showtasklist":
		list = true
	case "切换到下一个任务", "下一个任务", "nexttask", "switchtonexttask":
		delta = 1
	case "切换到上一个任务", "上一个任务", "previoustask", "switchtoprevioustask":
		delta = -1
	default:
		switch {
		case strings.HasPrefix(compact, "切换到第") && strings.HasSuffix(compact, "个任务"):
			n := strings.TrimSuffix(strings.TrimPrefix(compact, "切换到第"), "个任务")
			digits := []string{"", "一", "二", "三", "四", "五", "六", "七", "八", "九", "十"}
			ordinal = slices.Index(digits, n)
			if ordinal < 0 {
				ordinal, _ = strconv.Atoi(n)
			}
		case strings.HasPrefix(words, "switch to task "):
			name = strings.TrimSpace(strings.TrimPrefix(words, "switch to task "))
			if n, err := strconv.Atoi(name); err == nil {
				ordinal, name = n, ""
			}
		case strings.HasPrefix(words, "切换到任务"):
			name = strings.TrimSpace(strings.TrimPrefix(words, "切换到任务"))
		default:
			return false
		}
	}
	p := &a.panel
	tabs := p.voiceTabs
	p.voiceTabs = nil
	source := a.task(from)
	if source == nil || !a.taskInFront() || p.current != from || a.tasks.to != from || !p.draft || a.tasks.sending || a.sess.State.Live() || a.renaming || a.answer.inserting || source.inserting || source.sending || len(source.snap.Asks) > 0 || !slices.Equal(tabs, p.ids) || !slices.Contains(tabs, from) {
		a.showNotice(sessionNotice{text: i18n.T("Check the current task before switching."), info: true})
		return true
	}
	if list {
		a.panelOpenMain()
		return true
	}
	index := ordinal - 1
	if delta != 0 {
		index = (slices.Index(tabs, from) + len(tabs) + delta) % len(tabs)
	} else if name != "" {
		index = -1
		for i, id := range tabs {
			if item := a.task(id); item != nil && strings.EqualFold(strings.TrimSpace(item.title()), name) {
				if index >= 0 {
					a.showNotice(sessionNotice{text: i18n.T("Multiple tasks match. Say the task number."), info: true})
					return true
				}
				index = i
			}
		}
	}
	if index < 0 || index >= len(tabs) || a.task(tabs[index]) == nil {
		a.showNotice(sessionNotice{text: i18n.T("No matching task tab."), info: true})
		return true
	}
	if id := tabs[index]; id != from {
		a.panelShowTask(id)
	}
	return true
}
