package main

// What a task asks of the user: a question, with options or without, or
// the permission for one step, when the user wants to be asked (Settings
// → Tasks). A request says in a sentence what it would do and where;
// the command, or what a write puts in its file, is a click away.

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

type taskAskViewState struct {
	ID string `json:"id"`
	// Questions are what it asks, Answered how many have an answer.
	Questions []taskQuestionViewState `json:"questions"`
	Answered  int                     `json:"answered"`
	// Or a permission: Sentence is what it would do, Where the folder,
	// Writes the first lines of what a write puts in its file or Command
	// the command itself, Reason why (Harness's words), and Warning what
	// allowing it risks, when that is more than one file.
	Sentence string `json:"sentence"`
	Where    string `json:"where"`
	Writes   string `json:"writes"`
	Command  string `json:"command"`
	// ShowCommand: only the command says what it would do.
	ShowCommand bool   `json:"showCommand,omitempty"`
	Reason      string `json:"reason"`
	Warning     string `json:"warning"`
	Checking    bool   `json:"checking,omitempty"`
}

type taskQuestionViewState struct {
	ID      string                `json:"id"`
	Text    string                `json:"text"`
	Options []taskOptionViewState `json:"options"`
}

type taskOptionViewState struct {
	Label  string `json:"label"`
	Detail string `json:"detail"`
	Chosen bool   `json:"chosen"`
}

// taskWritesLines is how many lines of what a write puts in its file show.
const taskWritesLines = 8

// taskStepArgs are the arguments of a step that its words come from.
type taskStepArgs struct {
	Command       string `json:"command"`
	Description   string `json:"description"`
	Justification string `json:"justification"`
	Path          string `json:"path"`
	FilePath      string `json:"file_path"`
	Permissions   string `json:"sandbox_permissions"`
	Content       string `json:"content"`
	NewString     string `json:"new_string"`
}

func stepArgs(step harness.Step) taskStepArgs {
	var args taskStepArgs
	_ = json.Unmarshal([]byte(step.Input), &args) // none: the step's tool and detail say it
	if args.FilePath == "" {
		args.FilePath = args.Path
	}
	return args
}

// buildTaskAsk shows a request whole: characters that could hide or
// reorder a part of it are spelled out (plainText).
func buildTaskAsk(translator *i18n.Translator, ask harness.Ask, in taskStateInput) taskAskViewState {
	view := taskAskViewState{ID: ask.ID}
	if len(ask.Questions) > 0 {
		chosen := in.Choices[ask.ID]
		for _, q := range ask.Questions {
			question := taskQuestionViewState{ID: q.ID, Text: plainText(q.Text)}
			for _, o := range q.Options {
				question.Options = append(question.Options, taskOptionViewState{Label: plainText(o.Label), Detail: plainText(o.Detail), Chosen: chosen[q.ID] == o.Label})
			}
			if chosen[q.ID] != "" {
				view.Answered++
			}
			view.Questions = append(view.Questions, question)
		}
		return view
	}
	step, args := ask.Step, stepArgs(ask.Step)
	file := step.Tool == "write" || step.Tool == "edit"
	view.Sentence = plainText(oneLine(args.Description))
	if view.Sentence == "" {
		view.Sentence = plainText(taskAskWords(translator, step, in.Dir, in.Home))
	}
	view.Reason = plainText(oneLine(args.Justification))
	view.Where = translator.T("It needs to change something outside the task folder.")
	if step.Tool == screenTool {
		view.Sentence = translator.T("It wants to do this on the screen")
		view.Where = translator.T("SGLive asks before it sends, submits, deletes or pays.")
		view.Command, view.ShowCommand = plainText(step.Detail), true
		return view
	}
	if args.FilePath != "" && file {
		// The file by its name in the title, its folder in the line under it.
		path := args.FilePath
		if !filepath.IsAbs(path) && in.Dir != "" {
			path = filepath.Join(in.Dir, path)
		}
		folder := filepath.Dir(path)
		view.Sentence = plainText(taskAskWords(translator, harness.Step{Tool: step.Tool, Detail: filepath.Base(args.FilePath)}, "", ""))
		view.Where = translator.T("Outside the task folder: %s", plainText(homeShort(folder, in.Home)))
		if folder == in.Home {
			view.Where = translator.T("Outside the task folder, in your home folder") // "~" alone says nothing to most
		}
		lines := strings.Split(strings.TrimRight(args.Content+args.NewString, "\n"), "\n")
		if len(lines) > taskWritesLines {
			lines = append(lines[:taskWritesLines], "…")
		}
		view.Writes = plainText(strings.Join(lines, "\n"))
	} else if view.Command = plainText(strings.TrimSpace(args.Command)); view.Command == "" {
		view.Command = plainText(step.Input)
	}
	switch {
	case args.Permissions != "danger-full-access":
	case !file || args.FilePath == "":
		// Allowing a request allows that one call of that one tool: a
		// command or a patch then has no limits; a write is one file.
		view.Warning = translator.T("Runs once with no limits. It can change or delete anything your account can.")
	case in.PathChecks[ask.ID] == nil || !in.PathChecks[ask.ID].ready:
		view.Checking = true
		view.Warning = translator.T("Checking the file location…")
	case in.PathChecks[ask.ID].runs:
		view.Warning = translator.T("This file runs by itself later, and can then do anything your account can.")
	}
	return view
}

// taskAskWords says what a step that waits for the permission would do:
// nothing of it has happened yet, as a step's own words would have it.
func taskAskWords(translator *i18n.Translator, step harness.Step, dir, home string) string {
	switch step.Tool {
	case "bash":
		return translator.T("It wants to run a command")
	case "write":
		return translator.T("It wants to write %s", step.Detail)
	case "edit":
		return translator.T("It wants to edit %s", step.Detail)
	case "apply_patch":
		return translator.T("It wants to edit files")
	}
	return taskStepText(translator, step, dir, home)
}

// taskRunsPlaces are where a file is run or trusted without the user
// opening it, from the home folder: login items, keys, the shells' and
// git's startup files (a git alias runs commands) and the folders of
// commands on the PATH. Compared without case, as APFS names are.
var taskRunsPlaces = []string{
	"library/launchagents/", ".ssh/", ".config/autostart/", ".config/fish/", ".config/git/", "bin/", ".local/bin/",
	".zshrc", ".zprofile", ".zshenv", ".zlogin", ".zlogout", ".bashrc", ".bash_profile", ".bash_login", ".bash_logout", ".profile",
	".gitconfig",
}

// taskRunsRoots are the same, from the root: the system's (with /etc's
// real place) and Homebrew's.
var taskRunsRoots = []string{"/library/", "/etc/", "/private/etc/", "/usr/local/bin/", "/opt/homebrew/bin/"}

// taskRunsPath reports whether a file at path is run or trusted by the
// system or another program: then a write of it has no limits either. A
// relative path is from dir (none: it cannot be told, so it counts). The
// path is checked as written and as it really is, its links followed: a
// link elsewhere to ~/.zshrc is ~/.zshrc.
func taskRunsPath(path, dir, home string) bool {
	if !filepath.IsAbs(path) {
		if dir == "" {
			return true
		}
		path = filepath.Join(dir, path)
	}
	clean := filepath.Clean(path)
	homes := []string{home}
	if real := taskRealPath(home); home != "" && real != home {
		homes = append(homes, real)
	}
	for _, p := range []string{clean, taskRealPath(clean)} {
		if taskRunsOne(p, homes) {
			return true
		}
	}
	return false
}

func taskRunsOne(path string, homes []string) bool {
	lower := strings.ToLower(path)
	if strings.Contains(lower, "/.git/hooks/") || strings.HasSuffix(lower, "/.git/config") {
		return true
	}
	for _, root := range taskRunsRoots {
		if strings.HasPrefix(lower, root) {
			return true
		}
	}
	// A file that can be run already: what it gets is what runs next.
	if st, err := os.Stat(path); err == nil && st.Mode().IsRegular() && st.Mode().Perm()&0o111 != 0 {
		return true
	}
	for _, home := range homes {
		rest, ok := strings.CutPrefix(lower, strings.ToLower(home)+"/")
		if !ok || home == "" {
			continue
		}
		for _, place := range taskRunsPlaces {
			if rest == strings.TrimSuffix(place, "/") || strings.HasPrefix(rest, place) {
				return true
			}
		}
	}
	return false
}

// taskRealPath is path with the links of its longest part that exists
// followed: a file that does not exist yet is where its folder really is.
func taskRealPath(path string) string {
	rest := ""
	for cur := filepath.Clean(path); ; cur = filepath.Dir(cur) {
		if real, err := filepath.EvalSymlinks(cur); err == nil {
			return filepath.Join(real, rest)
		}
		if parent := filepath.Dir(cur); parent == cur {
			return path
		}
		rest = filepath.Join(filepath.Base(cur), rest)
	}
}

// Only a new file approval needs filesystem access. Keep rendering both
// cards from memory while a slow volume is being checked.
type taskPathCheck struct {
	step        harness.Step
	ready, runs bool
}

func (a *app) checkTaskPaths(item *taskItem) {
	var checks map[string]*taskPathCheck
	old := item.pathChecks
	item.pathChecks = nil
	for _, ask := range item.snap.Asks {
		if len(ask.Questions) > 0 || (ask.Step.Tool != "write" && ask.Step.Tool != "edit") {
			continue
		}
		args := stepArgs(ask.Step)
		if args.Permissions != "danger-full-access" || args.FilePath == "" {
			continue
		}
		if checks == nil {
			checks = make(map[string]*taskPathCheck)
			item.pathChecks = checks
		}
		if prev := old[ask.ID]; prev != nil && prev.step == ask.Step {
			checks[ask.ID] = prev
			continue
		}
		check := &taskPathCheck{step: ask.Step}
		checks[ask.ID] = check
		dir, home := item.dir, a.homeDir
		a.async(func() {
			runs := taskRunsPath(args.FilePath, dir, home)
			a.post(func() {
				if item.pathChecks[ask.ID] == check {
					check.runs, check.ready = runs, true
				}
			})
		})
	}
}

func (item *taskItem) pathReady(id string) bool {
	check := item.pathChecks[id]
	return check == nil || check.ready
}
