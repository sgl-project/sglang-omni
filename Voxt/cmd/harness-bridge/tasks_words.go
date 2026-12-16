package main

import (
	"fmt"
	"slices"
	"strings"
)

// words are the user's request, and the chat before it that dsh does not
// know yet.
func (talk *talk) words(o order) (words, background string) {
	words = o.Task
	chat := o.Chat
	// Something may have been said to the user after they asked, and a pause
	// cuts what they say into several lines.
	end := len(chat)
	for end > 0 && chat[end-1].Role != "user" {
		end--
	}
	from := end
	for from > 0 && chat[from-1].Role == "user" && (from == end || !talk.knows(chat[from-1])) {
		from--
	}
	if from < end {
		var texts []string
		for _, l := range chat[from:end] {
			texts = append(texts, l.Text)
		}
		words, chat = strings.Join(texts, "\n"), slices.Delete(slices.Clone(chat), from, end)
	}
	var b strings.Builder
	for _, l := range slices.Concat(o.PriorChat, chat) {
		if talk.knows(l) {
			continue
		}
		who := "助手"
		if l.Role == "user" {
			who = "用户"
		}
		fmt.Fprintf(&b, "%s：%s\n", who, l.Text)
	}
	if n := len(o.Chat); n > 0 {
		talk.given, talk.told = o.Chat[n-1].At, nil
	}
	if b.Len() == 0 {
		return words, ""
	}
	return words, "[这是之前的聊天，只供参考，不是要你做的事。]\n" + b.String() + "[之前的聊天到此为止。下面是用户现在交给你做的事，原话：]"
}

// knows reports whether dsh was given a line of the chat before.
func (talk *talk) knows(l line) bool {
	return l.At <= talk.given || l.Role == "user" && slices.Contains(talk.told, l.Text)
}
