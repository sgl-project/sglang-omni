package main

import (
	"fmt"
	"slices"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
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

// why is what the user hears when a task failed.
var why = map[harness.Reason]string{
	harness.ReasonStop:    "我还不能确认后台进程是不是都停了。",
	harness.ReasonBackup:  "任务文件夹备份失败，这次请求未执行。",
	harness.ReasonVersion: "没能备份原文件，已阻止这次编辑。",
	harness.ReasonExit:    "DeepSeek Harness 意外退出了。请先检查已修改的文件，再决定是否继续。",
	harness.ReasonInstall: "这台电脑上没有装好 DeepSeek Harness。",
	harness.ReasonKey:     "DeepSeek API 密钥未填写或无效。",
	harness.ReasonBalance: "DeepSeek 账户的余额用完了。",
	harness.ReasonNetwork: "这台电脑连不上 DeepSeek，检查一下网络再试。",
	harness.ReasonBusy:    "DeepSeek 现在太忙，过一会儿再试。",
	harness.ReasonLength:  "回答过长，任务可能尚未完成。请检查已有结果。",
}
