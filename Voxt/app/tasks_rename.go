package main

import "strings"

func (item *taskItem) title() string {
	if item.name != "" {
		return item.name
	}
	return item.request()
}

// A display name never replaces the original request in the conversation.
func (item *taskItem) request() string {
	words := item.snap.Words
	if len(item.turns) > 0 {
		words = item.turns[0].Words
	}
	if len(words) == 0 {
		return ""
	}
	return words[0]
}

func (a *app) nameTask(id, name string) {
	item := a.task(id)
	if item == nil {
		return
	}
	name = strings.Join(strings.Fields(name), " ")
	if runes := []rune(name); len(runes) > sessionNameMax {
		name = string(runes[:sessionNameMax])
	}
	if item.name == name {
		return
	}
	item.name = name
	a.buildTrayMenu()
	if !item.private {
		a.saveTasks()
	}
	if a.win != nil {
		a.win.Invalidate()
	}
	a.syncTaskPanel()
}
