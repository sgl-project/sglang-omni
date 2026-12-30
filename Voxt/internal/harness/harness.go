// Package harness drives DeepSeek Harness (dsh) for one conversation:
// what the user says goes in (Say), what dsh does, asks and answers comes
// out (Snapshot), and the user can stop it at any time (Stop).
//
// A Session is one conversation with dsh, in a process of its own. Words
// that come while dsh works go into the turn that runs; words that come
// while it rests start the next turn of the same conversation. dsh is at
// rest only when nothing of its is left to run: no turn, no subagent and
// no command in the background. It then waits for the user; that is no
// claim that the work is done, which only dsh's own words can tell.
//
// The signed desktop app supplies the runtime. Each client uses a home
// of its own: the user's ~/.dsh is not touched. Its SDK protocol can
// neither reach a turn that runs nor end one, so it is started with a
// small plugin that can (plugin/index.mjs).
package harness

import (
	"context"
	"errors"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/foldersnap"
	"github.com/sgl-project/sglang-omni/Voxt/internal/trust"
)

// Config says how a Session runs dsh.
type Config struct {
	// Command is the runtime's program (FindRuntime), after whatever has
	// to start it, such as a sandbox.
	Command []string
	// Verify, if set, checks the last argument (the dsh executable) before every launch, including
	// a restart of a conversation whose executable may have changed.
	Verify func(context.Context, string) error
	// Home is the folder the runtime keeps its sign-in and its
	// conversations in. It must exist.
	Home string
	// Dir is the folder dsh works in. It must exist.
	Dir string
	// BackupDir, when set, saves the task folder before each request
	// and enables copies before individual write and edit calls in it.
	BackupDir string
	// ID is the Snapshot.ID of an earlier Session to go on with, in the
	// same Home and Dir; "" starts a new conversation.
	ID          string
	PriorTokens int // reported usage saved with this conversation

	// Approve: dsh writes in Dir only and asks for the rest (Ask.Step).
	// Without Approve dsh can write outside Dir. Both settings keep the
	// Mac private file guards and require approval for outside reads.
	Approve       bool
	BrowserLabels map[string]string
	Computer      bool // Offer the optional macOS accessibility tool.
	// Account is "chrome" if pages that need the user's account open in their
	// own Chrome, and anything else for a browser of Voxt's.
	Account string
	// BaseURL and Model select a Chat Completions endpoint together.
	// Leave both empty for the built-in DeepSeek route.
	BaseURL, Model string
	// Env is added to the program's environment.
	Env []string
	// Bare: of this program's own environment dsh gets only what it needs
	// to run and to reach the network, and nothing that opens other doors,
	// such as the user's ssh-agent.
	Bare bool
}

// State is what a Session does.
type State string

const (
	Waiting  State = "waiting"  // at rest: for the user's first or next words
	Working  State = "working"  // also while it starts, or a command of its runs in the background
	Asking   State = "asking"   // for an answer (Snapshot.Asks)
	Stopping State = "stopping" // cancellation is pending
	Stopped  State = "stopped"  // by Stop: at rest, as Waiting
	Failed   State = "failed"   // Snapshot.Reason and Err: at rest too, Say tries again
)

// Busy reports whether it works or waits for an answer.
func (s State) Busy() bool { return s == Working || s == Asking || s == Stopping }

// Reason names a failure that needs words of its own; "" for any other.
type Reason string

const (
	ReasonInstall  Reason = "install"  // there is no runtime to start
	ReasonKey      Reason = "key"      // DeepSeek did not accept the key, or there is none
	ReasonBalance  Reason = "balance"  // the account has no balance left
	ReasonNetwork  Reason = "network"  // DeepSeek was not reached
	ReasonBackup   Reason = "backup"   // the task folder could not be backed up
	ReasonPath     Reason = "path"     // refused an ambiguous file target
	ReasonVersion  Reason = "version"  // refused an edit because the original could not be saved
	ReasonFollowUp Reason = "followup" // the runtime may have accepted the words
	ReasonStop     Reason = "stop"     // some processes may still be running
	ReasonBusy     Reason = "busy"     // DeepSeek cannot answer now
	ReasonBudget   Reason = "budget"   // a turn hit the model usage guard
	ReasonRepeated Reason = "repeated" // repeated unchanged tool results
	ReasonRefused  Reason = "refused"  // the user refused maxRefusals steps
	ReasonLength   Reason = "length"   // an answer reached its length limit: what is done stays
)

// Snapshot describes the work since the Session was last at rest.
// ID, HasVersions, Agents and Tokens span the whole conversation. ID is
// "" until dsh took its first request: before that it can resume nothing.
type Snapshot struct {
	State  State
	Reason Reason
	Err    error // why it Failed
	ID     string
	// HasVersions reports whether VersionDir has earlier copies of files.
	HasVersions bool
	Backup      *foldersnap.Archive `json:"-"`

	// Agents are the IDs of its subagents' conversations, and of theirs, and
	// of one that never got to be this task's.
	Agents []string
	Words  []string // what the user said, the first words first
	Said   []Said   // what dsh said, in order
	// Result holds the final answer of a completed turn.
	Result string
	Todos  []Todo // its plan, as it last wrote it
	Steps  []Step
	Asks   []Ask // open ones, the oldest first
	// Background is how many commands and subagents still run after its
	// turn ended.
	Background int
	// StoppedProcesses is true only after confirming exit of processes we stopped this turn.
	StoppedProcesses bool
	// Retrying: a request to the model failed and is being tried again.
	Retrying        bool
	Tokens          int // sum of reported assistant usage across the conversation
	TurnTokens      int // since the last request from rest
	TurnAgentTokens int // included in TurnTokens
	Started         time.Time
	Ended           time.Time // zero while it is busy
}

// CompletedTodos counts plan items, never tool calls or files touched.
func (s Snapshot) CompletedTodos() int {
	done := 0
	for _, item := range s.Todos {
		if item.Status == "completed" {
			done++
		}
	}
	return done
}

// Said is one thing dsh said.
type Said struct {
	Text string
	At   time.Time
	// Reply: it answers what the user said while it worked.
	Reply bool
}

// Todo is one item of dsh's plan.
type Todo struct {
	Text string
	// Status is "pending", "in_progress" or "completed".
	Status string
}

// Step is one use of a tool.
type Step struct {
	sessionID string // the originating session, including a helper
	ID        string
	Tool      string // dsh's name for it, such as "bash" (ShellTool)
	Detail    string // its main argument on one line, shortened: a label only
	Input     string // all of its arguments, as JSON
	Done      bool
	Failed    bool
	Passive   bool `json:",omitempty"` // read/open, retained when history drops Input
	Denied    bool `json:",omitempty"` // the user refused this call, even before its result arrives
	Started   time.Time
	Account   string `json:"-"` // the host whose sign-in it uses, once Voxt has seen what it does
}

// NeedsReview guards both automatic continuation and the Resume button.
// A click can take effect before its reply arrives. Older checkpoints
// without action metadata cannot prove that a screen step was passive.
func (s Snapshot) NeedsReview() bool {
	if s.Reason == ReasonFollowUp {
		return true
	}
	for _, step := range s.Steps {
		if (step.Tool == "voxt_browser" || step.Tool == "voxt_computer") && !step.Passive {
			return true
		}
	}
	return false
}

// Ask is what dsh waits for, however long it takes: the user's permission
// for Step (Allow), or with Questions the user's answers (Answer). Words
// said meanwhile (Say) answer the questions too.
type Ask struct {
	ID string
	// Step is what it wants to do: show Step.Input whole, Detail is
	// shortened.
	Step      Step
	Questions []Question

	Matched bool          `json:"-"` // verified tool and top-level session
	Facts   trust.Facts   `json:"-"` // Step is "" where the app keeps its own rules: documents and commands
	Verdict trust.Verdict `json:"-"` // whether an answer can hold for the turn

	// What the plugin saw of the step, checked against its arguments.
	Op      string      `json:"-"` // "open", "read", "click", "fill", "sign_in", "mail_send" or "app"
	Origin  string      `json:"-"`
	Account string      `json:"-"` // the browser profile: "" is signed out, "once:..." a sign-in in Voxt's window, "chrome:..." the user's Chrome
	Control string      `json:"-"` // the label of the control as the page shows it
	Stage   string      `json:"-"` // of a sign-in: "ask", "done" once the window is open, "again" if it was not done yet
	Mail    *MailReview `json:"-"`

	MailRead        bool   `json:"-"` // an Apple Mail accessibility read
	ComputerConsent string `json:",omitempty"`
}

// Question is one thing dsh asks.
type Question struct {
	ID      string
	Text    string
	Options []Option
}

// Option is one answer a Question offers.
type Option struct{ Label, Detail string }

var (
	// ErrStopping: the Session is being stopped. The words are not taken;
	// say them once it is Stopped.
	ErrStopping = errors.New("DeepSeek Harness is being stopped")
	// ErrNoAsk: the ask was answered already, or dsh gave it up.
	ErrNoAsk = errors.New("the request is no longer open")
)

func (c Config) confined() bool {
	return len(c.Command) > 0 && c.Command[0] == "/usr/bin/sandbox-exec"
}

// ShellTool reports whether dsh's tool runs a command: bash on a Mac,
// pwsh (PowerShell) on Windows. Their arguments are the same.
func ShellTool(name string) bool { return name == "bash" || name == "pwsh" }
