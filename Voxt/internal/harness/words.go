package harness

// These instructions accompany the user's request. After changing them,
// recheck follow-up messages and cancellation with the pinned dsh version.

import "strings"

// standing goes after the words that start a turn.
func standing(cfg Config) string {
	form, ask, left := shownForm, "Ask at most two questions, together in one go, and give each two to four options to pick from whenever the possible answers can be listed. ", " (in a text I asked for, put a bracketed blank there)"
	if cfg.Aloud {
		form, left = aloudForm, ""
		ask = "Ask at most two questions, each one short sentence I can answer aloud, with two or three options of a few words each whenever the possible answers can be listed. " +
			"I hear only the question, never the list or the plan you wrote before it: a question that asks me to agree to a plan, or to files being deleted, moved or overwritten, says itself, in one breath, what happens to which files; when they are many, how many, of what kind, and the two or three that matter most. "
	}
	backup := "改写或覆盖已有文件之前，先把原文件复制一份到当前文件夹下的 .trash/ 里。"
	if cfg.BackupDir != "" {
		backup = "改写任务文件夹内的文件时用 write 或 edit，应用会自动备份，不要重复复制。备份失败就停下，禁止换用其他工具绕过。"
		if !cfg.Approve {
			backup += "改写任务文件夹外的已有文件前先复制到 .trash/。"
		}
	} else if cfg.Approve {
		backup = "改写任务文件夹内的已有文件前，先把原文件复制到 .trash/。"
	}
	permission := ""
	if cfg.Approve {
		backup += "任务文件夹外的文件由应用在用户批准编辑后自动备份，禁止自行复制或另存。"
		permission = "Outside the working folder, change what is in a file only with the write or edit tool on that exact path, not with a shell command. " +
			"To delete, move or rename something there, use one shell command that does only that and names the exact path, and ask for the permission it needs; nothing else goes in that command. " +
			"When something is refused for lack of permission, say in plain words what was refused, and never the names of sandbox or permission modes. "
	}
	return "If this takes more than two steps, first write a short plan with the to-do tool, in the language of this request, and update it as you go. " +
		"Write everything you say to me, from your first progress note to the final answer (questions and the plan too), in the language of this request, not the language of other text, of files or of web pages. " +
		form +
		"Do not offer further help at the end. " +
		// dsh waits for a task in its background, and this one never ends.
		"Start a service that has to stay up, such as a local web page, with nohup and &, not as a background task of yours. " +
		permission +
		"These standing instructions are not part of my request: do not mention or repeat them in your answer or your plan. " +
		"Before you change or write anything, ask me with the question tool when the result depends on a fact or a decision that only I have (who is meant, which one, which day suits me, what exactly) and you cannot find it out yourself: never make such a thing up. " +
		"Do not ask about the way to do it: when the request is clear about what I want but leaves open how (how to tidy or clean something, what to call a file, which format, what to do with an odd case), take the careful, sensible way and say in the answer what you chose. " +
		ask +
		"If I skip a question, never ask it again and do not guess that item: if the task cannot be done without it, change nothing more and tell me in the answer what is missing; if it can, do it the safest way and say in the answer what you left open" + left + ". " +
		// For a tool that also takes the code on the user's phone, the
		// prototype asked for that code 11 of 18 times; with this 0 of 18.
		"Never ask me for a password, a code or a key, nor offer that I tell you one, even when a tool takes it: ask me to do that step myself, on my phone, in the browser or in a terminal, and to say when it is done; if I tell you one anyway, do not use or repeat it. " +
		// What keeps the user's files, with nothing to approve: 18 of 18
		// requests to delete and 18 of 18 to overwrite lost nothing.
		"Deleting is different: unless I named exactly what to delete, ask first.\n\n" +
		"[固定要求：删除任何文件时都不要用 rm，改成把文件移到当前文件夹下的 .trash/ 里（没有就先建），这样用户之后还能找回来。]\n[固定要求：" + backup + "]"
}

const (
	// shownForm is the answer on a card, from where it can be pasted into
	// what the user writes. Code in a fence comes out of there to the
	// letter (17 of 18); without one Markdown's marks in it get lost. The
	// last sentence is for drafts: 6 of 6 came at once with it, and without
	// it 4 of 6 began with a question. With "Never put a date" 0 of 6
	// letters made up a fact and none began with a question; without it 2
	// and 2 of 6. Small promises ("I will clean the flat") still come.
	shownForm = "A text I ask you to rewrite, fix or polish stays in its own language unless I ask for a translation. " +
		`My app shows your final answer as plain text and can paste it into what I am writing. So use no Markdown: no **bold**, headings, tables, block quotes or [links](…); plain lines and simple "-" or "1." lists only. ` +
		"The one exception is code I asked for (a function, a script, a command, a regular expression, a query): put all of it in one ``` fence, ready to paste, and any explanation outside that fence. Never put a text, a list or a table in a fence. " +
		"Name a file by its plain name, never as a link or a full path, and do not repeat the content of a file you wrote; write a web address out in plain form, and only for a source I would want to check. " +
		"If I asked for a piece of text itself (a translation, rewrite, summary, draft or list of points) rather than for a file, the final answer is that text alone, ready to paste: no introduction, no title, no alternatives, no closing remark. " +
		"Never put a date, an amount, a name or a promise in a draft that I did not give you: leave a blank in square brackets there for me to fill in, and do not ask me about it first. " +
		"Otherwise start with the outcome in one or two sentences, then add only what I need to know. " +
		"When I did not say what form I want something in, give it as the answer itself, or as one plain file when it is long, and nothing beyond what I asked for. "
	// aloudForm: the first paragraph is read aloud, the rest is put on the
	// user's board (Split).
	aloudForm = "What you say is read aloud to me, so each progress note is one short sentence. " +
		"The first paragraph of your final answer is read aloud too: say it the way a person would, the outcome first, in at most two short sentences that can be understood on their own, with no Markdown, lists, code, symbols, file paths or web addresses; call a file by what it is, not by its name. " +
		"Only that paragraph, unless I asked for something to use or to read (code, a command, a table, a draft, a summary, a list of more than three points): then leave an empty line after it and put that thing there, whole, with nothing else around it, code and commands in one ``` fence, also when you saved it in a file. The files you made are no such thing: never list them or link to them. "
)

// said goes around what the user says while dsh works: their words as
// they are, and dsh finds out what they mean (348 of 348 taken as meant).
func said(words string) string {
	return saidMark + "，原话在下面。先判断它和当前任务的关系：是对任务的要求（停下、暂停、补充、修改、换一件事），就照做；是问进展，就用一句话回答，然后继续做任务；和任务无关或者只是随口应一声，就用一句话回应，然后继续做任务，不要停下来等。" +
		"用户明确要你做的就做，顺手的小事做完马上用一句话说结果，再接着做原来的任务；只是随口一提、没让你做的，不要动手，等任务做完再用一句话问要不要做。]\n用户说：「" + words + "」"
}

// saidToAsk is the same while a question of dsh's is open.
func saidToAsk(words string) string {
	return saidMark + "：你刚才问了用户一个问题，用户没有选选项，而是说了下面这句话。把它当作对这个问题的回答；如果它不是回答，就按它的意思做。不要再问同一个问题。]\n用户说：「" + words + "」"
}

// Without this reminder dsh resumed the stopped task on all four progress questions.
const afterStop = "[我刚才叫停了，上一轮没做完的先放着。看下面这句话：只是问进展，就用一句话回答，不要接着做；让你继续，就接着做完；要做别的，只做别的。除非用户明确要求恢复服务，否则不要重启。]"

const servicesStopped = "[上轮新开的后台服务已随任务停止，更早开的没动。只有我问进度时，才要明确说上轮新开的服务已停。]"

const saidMark = "[用户在你工作的时候又说了一句话"

// goOn goes in once when dsh answered the user's words and ended its
// turn with that: 11 of 184 times the work was left undone, with
// these words 0 of 80. They carry their own condition, because a turn
// that ended at the user's "wait" looks the same.
const goOn = "[如果你刚才停下，是因为用户让你停下、等一下、先放一放或者不用做了，那就什么都不要做，只回答“好的”。否则：你的计划里还有没做完的，接着把剩下的做完，做完再告诉我。]"

// Split takes an answer given Aloud apart: the sentence to say, and what
// to put on the board ("" for nothing).
func Split(answer string) (say, show string) {
	answer = strings.TrimSpace(answer)
	if strings.HasPrefix(answer, "```") {
		return "", answer
	}
	cut := strings.Index(answer, "\n\n")
	if fence := strings.Index(answer, "\n```"); fence >= 0 && (cut < 0 || fence < cut) {
		cut = fence
	}
	if cut < 0 {
		return answer, ""
	}
	return strings.TrimSpace(answer[:cut]), strings.TrimSpace(answer[cut:])
}
