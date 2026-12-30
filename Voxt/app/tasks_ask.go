package main

// What a task asks of the user: a question, with options or without, or
// the permission for one step, when the user wants to be asked (Settings
// → Tasks). A request says in a sentence what it would do and where;
// the command, or what a write puts in its file, is a click away.

import (
	"encoding/json"
	"os"
	"path/filepath"
	"runtime"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/foldersnap"
	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

type taskAskViewState struct {
	Mail   *taskMailDraft `json:"-"`
	SignIn bool           `json:"-"`
	ID     string         `json:"id"`
	// Questions are what it asks, Answered how many have an answer.
	Questions []taskQuestionViewState `json:"questions"`
	Answered  int                     `json:"answered"`
	// Or a permission: Sentence is what it would do, Where the folder,
	// Preview the proposed changes or message, Command
	// the command itself, Reason why (Harness's words), and Warning what
	// allowing it risks, when that is more than one file.
	Confirm     string             `json:"confirm,omitempty"`
	Impact      string             `json:"impact,omitempty"`
	Sentence    string             `json:"sentence"`
	Where       string             `json:"where"`
	Preview     []taskPreviewField `json:"preview,omitempty"`
	Command     string             `json:"command"`
	Reason      string             `json:"reason"`
	Warning     string             `json:"warning"`
	File        bool               `json:"file,omitempty"`
	ToolDetails bool               `json:"toolDetails,omitempty"`
	Checking    bool               `json:"checking,omitempty"`
	ShowCommand bool               `json:"showCommand,omitempty"`
	OfferMore   string             `json:"-"` // the button that allows more than this step, "" for none
	ForFolder   bool               `json:"-"`
	Reusable    bool               `json:"reusable,omitempty"`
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

type taskPreviewField struct {
	Label string `json:"label"`
	Text  string `json:"text"`
	Short string `json:"short,omitempty"`
}

// taskStepArgs are the arguments of a step that its words come from.
type taskStepArgs struct {
	CC  json.RawMessage `json:"cc"`
	BCC json.RawMessage `json:"bcc"`

	Enabled *bool           `json:"enabled"`
	To      json.RawMessage `json:"to"`
	URL     string          `json:"url"`
	Query   string          `json:"query"`

	ApprovedBuilds json.RawMessage `json:"approvedBuilds"`
	RuntimeVersion string          `json:"runtimeVersion"`
	App            string          `json:"app"`
	Label          string          `json:"label"`
	Element        string          `json:"element"`
	Value          string          `json:"value"`
	Pattern        string          `json:"pattern"`
	Subject        string          `json:"subject"`
	Action         string          `json:"action"`
	Target         string          `json:"target"`
	Command        string          `json:"command"`
	Description    string          `json:"description"`
	Justification  string          `json:"justification"`
	Path           string          `json:"path"`
	FilePath       string          `json:"file_path"`
	Permissions    string          `json:"sandbox_permissions"`
	Body           string          `json:"body"`
	OldString      string          `json:"old_string"`
	ReplaceAll     bool            `json:"replace_all"`
	Content        *string         `json:"content"`
	NewString      *string         `json:"new_string"`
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
	view.Reason = plainText(oneLine(args.Justification))
	if step.Tool == screenTool {
		view.Sentence = translator.T("It wants to do this on the screen")
		view.Where = translator.T("SGLive asks before it sends, submits, deletes or pays.")
		view.Command, view.ShowCommand = plainText(step.Detail), true
		return view
	}
	switch {
	case step.Tool == "voxt_browser":
		if ask.Op == "read" { // of the page that an open loaded
			args.Action = "read"
		}
		if ask.Control != "" { // the page's own words: the task can leave them out or write them in another way
			args.Label = ask.Control
		}
		view.describeBrowser(translator, step, args)
		view.describeMailBrowser(translator, ask)
		if ask.Op == "open" { // the read that follows has no card of its own
			view.Impact = strings.TrimSpace(view.Impact + "\n" + translator.T("Your task model gets the page’s text and controls."))
		}
		if ask.Verdict.Offer {
			if ask.Facts.Clear {
				view.Warning = ""
			}
			view.OfferMore = translator.T("Allow this site for this task")
			impact := siteImpact(translator, ask.Origin)
			if ask.Verdict.Page {
				view.OfferMore, impact = translator.T("Allow typing on this page for this task"), ""
			}
			if ask.Facts.Page.Key != "" {
				impact = translator.T("This page can save text as it is typed. If you allow more than this step, the task can type here again without asking. Sending, submitting and deleting still ask.") + "\n" + impact
			}
			view.Impact = strings.TrimSpace(view.Impact + "\n" + impact)
			view.Confirm = translator.T("Allow once")
		}
	case step.Tool == "voxt_computer":
		view.describeComputer(translator, ask, args)
		if ask.Verdict.Offer {
			view.OfferMore = translator.T("Allow reads for this turn")
			view.Impact = translator.T("If you allow reads for this turn, the task model can see text and controls in Apple Mail, including other messages you open.")
		}
	case file && args.FilePath != "":
		// The file by its name in the title, its folder in the line under it.
		path := args.FilePath
		if !filepath.IsAbs(path) && in.Dir != "" {
			path = filepath.Join(in.Dir, path)
		}
		folder := filepath.Dir(path)
		name := plainText(filepath.Base(args.FilePath))
		if step.Tool == "write" {
			view.Sentence = translator.T("It wants to write %s", name)
		} else {
			view.Sentence = translator.T("It wants to edit %s", name)
		}
		view.Where = translator.T("Outside the task folder: %s", plainText(homeShort(folder, in.Home)))
		if rel, err := filepath.Rel(in.Dir, path); in.Dir != "" && err == nil && filepath.IsLocal(rel) {
			view.Where = translator.T("Folder: %s", plainText(homeShort(folder, in.Home)))
		} else if folder == in.Home {
			view.Where = translator.T("Outside the task folder, in your home folder") // "~" alone says nothing to most
		}
		view.describeFile(translator, step, args)
	case harness.ShellTool(step.Tool) && strings.TrimSpace(args.Command) != "":
		view.Sentence = commandPurpose(translator, strings.Trim(args.Command, " "))
		if d := oneLine(args.Description); d != "" {
			view.Impact = translator.T("The task says its goal is “%s”.", requestLabel(d))
		}
		view.Where = translator.T("Allow once runs the entire command, including all chained steps.")
		if args.Permissions != "danger-full-access" {
			view.Where += "\n" + requestLabel(strings.TrimSpace(args.Command))
		}
		view.Command = plainText(strings.TrimSpace(args.Command))
	default:
		view.describeTool(translator, step, args)
	}
	switch {
	case args.Permissions != "danger-full-access":
	case !file || args.FilePath == "":
		// Allowing a request allows that one call of that one tool: a
		// command or a patch then has no limits; a write is one file.
		warning := translator.T("Runs once with no limits. It can change or delete anything your account can.")
		if view.Warning != "" {
			warning = view.Warning + "\n" + warning
		}
		view.Warning = warning
	case in.PathChecks[ask.ID] == nil || !in.PathChecks[ask.ID].ready:
		view.Checking = true
		view.Warning = translator.T("Checking the file location…")
	case in.PathChecks[ask.ID].file.Path != "":
		view.Reusable = true
		view.ForFolder = filepath.Dir(in.PathChecks[ask.ID].file.Path) != in.Home
		if view.ForFolder {
			view.Impact += "\n" + translator.T("Folder access allows this operation on other text documents in this folder for this turn, including overwrites. Subfolders are excluded.")
		}
	case in.PathChecks[ask.ID].runs:
		view.Warning = translator.T("This file may run automatically or control other programs. Changes could affect your account.")
	}
	return view
}

func siteImpact(translator *i18n.Translator, site string) string {
	return translator.T("If you allow this site for this task, it can open pages at %s, read them, type and click there. Sending, submitting, buying, deleting, other changes and signing in still ask.", site)
}

// taskRunsPlaces are where a file is run or trusted without the user
// opening it, from the home folder: login items, keys, the shells' and
// git's startup files (a git alias runs commands) and the folders of
// commands on the PATH. Compared without case, as APFS names are.
var taskRunsPlaces = []string{
	"library/launchagents/", ".ssh/", ".config/autostart/", ".config/fish/", ".config/git/", "bin/", ".local/bin/",
	".cargo/bin/", "go/bin/", ".nvm/versions/node/", ".pyenv/versions/",
	".zshrc", ".zprofile", ".zshenv", ".zlogin", ".zlogout", ".bashrc", ".bash_profile", ".bash_login", ".bash_logout", ".profile",
	".gitconfig",
	// Windows: the Startup folder, PowerShell's profiles, and the folders of
	// commands that installers put on the PATH.
	"appdata/roaming/microsoft/windows/start menu/programs/startup/", "documents/windowspowershell/", "documents/powershell/",
	"appdata/local/microsoft/windowsapps/", "appdata/roaming/npm/", "scoop/shims/",
}

// taskRunsRoots are the same, from the root: the system's (with /etc's
// real place) and Homebrew's, or Windows' own folders, the programs' and
// the Startup folder of all users. Slashes, as filepath.ToSlash writes them.
var taskRunsRoots = runsRoots()

func runsRoots() []string {
	if runtime.GOOS != "windows" {
		return []string{"/library/", "/etc/", "/private/etc/", "/usr/local/bin/", "/opt/homebrew/bin/"}
	}
	var roots []string
	for _, name := range []string{"SystemRoot", "ProgramFiles", "ProgramFiles(x86)"} {
		if dir := os.Getenv(name); dir != "" {
			roots = append(roots, strings.ToLower(filepath.ToSlash(dir))+"/")
		}
	}
	if data := os.Getenv("ProgramData"); data != "" {
		roots = append(roots, strings.ToLower(filepath.ToSlash(filepath.Join(data, "Microsoft", "Windows", "Start Menu", "Programs", "Startup")))+"/")
	}
	return roots
}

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
	lower := strings.ToLower(filepath.ToSlash(path))
	if strings.Contains(lower, "/.git/hooks/") || strings.HasSuffix(lower, "/.git/config") {
		return true
	}
	for _, root := range taskRunsRoots {
		if strings.HasPrefix(lower, root) {
			return true
		}
	}
	// A file that can be run already: what it gets is what runs next. On
	// Windows its name says so.
	if windowsRuns(path) {
		return true
	}
	if st, err := os.Stat(path); err == nil && st.Mode().IsRegular() && st.Mode().Perm()&0o111 != 0 {
		return true
	}
	for _, home := range homes {
		rest, ok := strings.CutPrefix(lower, strings.ToLower(filepath.ToSlash(home))+"/")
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
		if real, err := foldersnap.RealPath(cur); err == nil {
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
	step                  harness.Step
	ready, runs, answered bool
	file                  harness.FilePermission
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
		dir, home, live := item.dir, a.homeDir, item.sglive
		a.async(func() {
			runs := taskRunsPath(args.FilePath, dir, home)
			var file harness.FilePermission
			var create bool
			if !runs && !live {
				file, create = ask.Document(home)
			}
			a.post(func() {
				if item.pathChecks[ask.ID] != check || a.quitting {
					return
				}

				check.runs, check.ready = runs, true
				if file.Path != "" && !check.answered && item.snap.State == harness.Asking && item.run != nil {
					check.file = file
					if item.permissions.allows(file, create) {
						check.answered = item.run.Allow(ask.ID, true) == nil
					}
				}
				if !check.answered && item.snap.State == harness.Asking {
					a.panelChanged(item, item.snap)
				}
			})
		})
	}
}

// A folded panel waits for the path check. An automatic reply should
// never pull the user back into the task.
func (item *taskItem) needsTaskReply(id string) bool {
	check := item.pathChecks[id]
	return check == nil || check.ready && !check.answered
}

// Do not redirect attention or voice input during a file check or while
// waiting for the SDK to reflect a decision. The real request stays intact.
func (item *taskItem) visibleSnapshot() harness.Snapshot {
	s := item.snap
	if s.State != harness.Asking || len(s.Asks) != 1 {
		return s
	}
	id := s.Asks[0].ID
	if !item.needsTaskReply(id) {
		s.State = harness.Working
		// An open card can still show the file check in progress.
		if check := item.pathChecks[id]; check == nil || check.ready {
			s.Asks = nil
		}
	}
	return s
}
