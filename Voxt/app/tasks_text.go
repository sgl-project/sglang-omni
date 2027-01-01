package main

// How a task's words and steps read on its card: what Harness said, its
// answer in two parts, a step as what it does, numbers in short.

import (
	"fmt"
	"regexp"
	"strings"
	"unicode"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// taskFileLink is a Markdown link to a file by its whole path, which
// Harness writes for a file it names: [notes.txt](</a/long/path/notes.txt>).
// Not one right after a word: ops[op](/a) is code.
var taskFileLink = regexp.MustCompile(`(^|[^\w)\]])\[([^\]\n]+)\]\((?:</[^>\n]*>|/[^)\s]*)\)`)

// taskText is what Harness said as the card shows it and Copy and Insert
// give it: word for word. Harness is asked for plain text, so what looks
// like a mark of Markdown is most likely code (ops[op](a, b), 2**3**2,
// SELECT `id`, a # comment), and taking marks off broke 3 of 6 real
// answers with code. Only the path of a file's link goes, which hides the
// sentence it is in.
func taskText(s string) string { return taskFileLink.ReplaceAllString(s, "$1$2") }

// taskAnswerViewState is an answer in its parts: what it gives to use
// (Give), which Insert and Copy take, and the words before and after it.
type taskAnswerViewState struct {
	inline *taskInlineReply
	dev    *developerResult
	Result *taskResult `json:"result,omitempty"`
	Lead   string      `json:"lead"`
	Give   string      `json:"give"`
	Code   bool        `json:"code"` // Give is code
	Rest   string      `json:"rest"`
}

// taskAnswer takes an answer apart. It gives the code of its first fence,
// word for word, else all of it. A second fence is an example or another
// way to do it, and stays in Rest: with all of it given, the words around
// the code were pasted too (2 of 4 real answers).
func taskAnswer(s string) taskAnswerViewState {
	var lead, give, rest []string
	fences, ticks := 0, 0 // ticks are the open fence's backticks, 0 outside one
	for line := range strings.SplitSeq(s, "\n") {
		n, info := codeFence(line)
		switch {
		case ticks == 0 && n > 0:
			ticks = n
			fences++
		case ticks > 0 && n >= ticks && info == "":
			ticks = 0
		case fences == 0:
			lead = append(lead, line)
		case ticks > 0 && fences == 1:
			give = append(give, line)
		default:
			rest = append(rest, line)
		}
	}
	if fences == 0 || ticks > 0 {
		text := strings.TrimSpace(taskText(s))
		result := parseTaskResult(text)
		return taskAnswerViewState{Give: text, Result: result, inline: taskInlineParts(text, result)}
	}
	words := func(lines []string) string { return strings.TrimSpace(taskText(strings.Join(lines, "\n"))) }
	return taskAnswerViewState{Lead: words(lead), Give: strings.Join(give, "\n"), Code: true, Rest: words(rest)}
}

// codeFence is how many backticks a code fence has and the words after
// them, 0 when line is none. As in Markdown, a fence closes at one with at
// least as many backticks and no words: a README in "````markdown" keeps
// the "```bash" blocks inside it.
func codeFence(line string) (ticks int, info string) {
	line = strings.TrimSpace(line)
	info = strings.TrimLeft(line, "`")
	if ticks = len(line) - len(info); ticks < 3 || strings.Contains(info, "`") {
		return 0, ""
	}
	return ticks, strings.TrimSpace(info)
}

// taskStepWords says what a step does as a person would: a command by
// what Harness said it is for; approval requests show the full command separately.
func taskStepWords(translator *i18n.Translator, step harness.Step, dir, home string) string {
	if step.Tool != "bash" {
		return taskStepText(translator, step, dir, home)
	}
	if d := oneLine(stepArgs(step).Description); d != "" {
		return translator.T("Running a command: %s", d)
	}
	return translator.T("Running a command")
}

// taskStepText says what a step does: what the tool does, in a word, and
// its main argument, a file by its path from the task's folder. A tool
// without a word of its own shows by dsh's name for it.
func taskStepText(translator *i18n.Translator, step harness.Step, dir, home string) string {
	detail := homeShort(step.Detail, home)
	if rest, ok := strings.CutPrefix(step.Detail, dir+"/"); ok && dir != "" {
		detail = rest
	}
	named := detail != "" && !strings.HasPrefix(detail, "{") // not the whole input for want of a main argument
	switch {
	case step.Account != "":
		return translator.T("Using your sign-in at %s", plainText(step.Account))
	case step.Tool == "voxt_browser":
		return translator.T("Uses the task browser")
	case step.Tool == "voxt_computer":
		return translator.T("Interacts with a Mac app")
	case step.ListsPlugins():
		return translator.T("Checks the plugin list")
	case step.Tool == "plugin_manager":
		return translator.T("Uses the plugin manager")
	case step.Tool == "subagent" || step.Tool == "subagent_fork":
		if named {
			return translator.T("Starts a helper: %s", detail)
		}
		return translator.T("Starts a helper")
	case step.Tool == "apply_patch":
		return translator.T("Edits files")
	case step.Tool == "job_output":
		return translator.T("Looks at the command's output") // of one that runs for long
	case step.Tool == "job_kill":
		return translator.T("Stops the command")
	case step.Tool == "job_list":
		return translator.T("Looks at the running commands")
	case !named:
	case step.Tool == screenTool:
		return detail
	case step.Tool == "bash":
		return translator.T("Runs %s", detail)
	case step.Tool == "read" || step.Tool == "read_image":
		return translator.T("Reads %s", detail)
	case step.Tool == "write":
		return translator.T("Writes %s", detail)
	case step.Tool == "edit":
		return translator.T("Edits %s", detail)
	case step.Tool == "glob" || step.Tool == "grep":
		return translator.T("Looks for %s", detail)
	case step.Tool == "web_search":
		return translator.T("Searches the web for %s", detail)
	case step.Tool == "web_fetch":
		return translator.T("Opens %s", detail)
	case step.Tool == "present":
		return translator.T("Hands over %s", detail)
	case step.Tool == "skill":
		return translator.T("Uses the skill %s", detail)
	}
	if detail == "{}" {
		detail = "" // no arguments: nothing to show
	}
	return strings.TrimSpace(step.Tool + "  " + detail)
}

// taskCount is a number of tokens in short: 850, 31k, 1.2M.
func taskCount(n int) string {
	switch {
	case n < 1000:
		return fmt.Sprintf("%d", n)
	case n < 1_000_000:
		return fmt.Sprintf("%dk", n/1000)
	case n%1_000_000 < 100_000:
		return fmt.Sprintf("%dM", n/1_000_000)
	}
	return fmt.Sprintf("%.1fM", float64(n)/1e6)
}

// oneLine is s on one line.
func oneLine(s string) string { return strings.Join(strings.Fields(s), " ") }

// homeShort is path from the home folder, as ~/…
func homeShort(path, home string) string {
	if rest, ok := strings.CutPrefix(path, home+"/"); ok && home != "" {
		return "~/" + rest
	}
	return path
}

// plainText spells out the control and format characters of s (the
// right-to-left marks, zero-width characters), but for line breaks.
func plainText(s string) string {
	var b strings.Builder
	for _, r := range s {
		if r != '\n' && (unicode.IsControl(r) || unicode.Is(unicode.Cf, r) || r == ' ' || r == ' ') {
			fmt.Fprintf(&b, "\\u{%x}", r)
			continue
		}
		b.WriteRune(r)
	}
	return b.String()
}
