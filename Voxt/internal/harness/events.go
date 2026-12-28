package harness

import (
	"bytes"
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"regexp"
	"slices"
	"strings"
	"time"
)

// event is what is used of a session.event of dsh's: its subagents send
// them too, under sessions of their own.
type event struct {
	SessionID string `json:"sessionId"`
	Event     struct {
		EventID json.RawMessage `json:"eventId"`
		Type    string          `json:"type"`
		Data    struct {
			CallID    string  `json:"callId"`
			Name      string  `json:"name"`
			Arguments string  `json:"arguments"`
			Message   words   `json:"message"`
			Content   content `json:"content"`
			Todos     []struct {
				Content string `json:"content"`
				Status  string `json:"status"`
			} `json:"todos"`
			Reason endReason `json:"reason"`
			Usage  struct {
				TotalTokens int `json:"totalTokens"`
			} `json:"usage"`
		} `json:"data"`
	} `json:"event"`
}

type words struct {
	ID         json.RawMessage `json:"id"`
	ToolCallID string          `json:"toolCallId"`
	IsError    bool            `json:"isError"`
	Content    content         `json:"content"`
}

// content is the text of a message, which dsh sends as a string or in blocks.
type content string

func (c *content) UnmarshalJSON(b []byte) error {
	var text string
	if json.Unmarshal(b, &text) == nil {
		*c = content(text)
		return nil
	}
	var blocks []struct{ Type, Text string }
	_ = json.Unmarshal(b, &blocks) // any other shape has no text
	for _, block := range blocks {
		if block.Type == "text" {
			*c += content(block.Text)
		}
	}
	return nil
}

// endReason is why a turn ended.
type endReason struct {
	Kind    string `json:"kind"`
	Message string `json:"message"`
	Error   struct {
		Message string `json:"message"`
		Status  int    `json:"status"`
	} `json:"error"`
}

// turnError is a turn that did not end well.
type turnError struct {
	reason Reason
	text   string
}

func (e *turnError) Error() string { return e.text }

// unreached is what dsh writes when the request to DeepSeek did not get
// through.
var unreached = regexp.MustCompile(`(?i)transport|fetch failed|ECONN|ENOTFOUND|EAI_AGAIN|ETIMEDOUT|timed? ?out|network`)

// noKey is what it writes when it has no key.
var noKey = regexp.MustCompile(`(?i)api[ _-]?key|credential|not (signed|logged) in|unauthori[sz]ed`)

func (r endReason) failure() *turnError {
	text := strings.TrimSpace(r.Message + " " + r.Error.Message)
	var reason Reason
	switch status := r.Error.Status; {
	case r.Kind == "completed":
		return nil
	case r.Kind == "max-tokens":
		reason = ReasonLength
	case status == http.StatusUnauthorized || status == 0 && noKey.MatchString(text):
		reason = ReasonKey
	case status == http.StatusPaymentRequired:
		reason = ReasonBalance
	case status == http.StatusTooManyRequests || status >= 500:
		reason = ReasonBusy
	case status == 0 && unreached.MatchString(text):
		reason = ReasonNetwork
	}
	return &turnError{reason, fmt.Sprintf("DeepSeek Harness ended its turn: %s %s", r.Kind, text)}
}

func reasonOf(err error) Reason {
	var turn *turnError
	switch {
	case errors.Is(err, ErrNotInstalled):
		return ReasonInstall
	case errors.As(err, &turn):
		return turn.reason
	case noKey.MatchString(err.Error()):
		return ReasonKey
	}
	return ""
}

// handle takes a message of the process p.
func (s *Session) handle(p *process, m incoming) {
	if p != s.p {
		return // it was given up
	}
	switch m.Method {
	case "voxt/backup":
		s.backupIntent(m.Params)
	case "session.event":
		var e event
		if json.Unmarshal(m.Params, &e) == nil {
			s.take(e)
		}
	case "approval/request":
		s.askPermission(p, m)
	case "user-question/ask":
		s.askQuestions(p, m)
	case "user-question.cancelled":
		var gone struct{ RequestID string }
		_ = json.Unmarshal(m.Params, &gone)
		for id, a := range s.asks {
			if a.request == gone.RequestID {
				_ = s.Answer(id, nil) // it ignores the answer
			}
		}
	default:
		if len(m.ID) > 0 {
			p.refuse(m.ID)
		}
	}
}

// take adds an event to the Snapshot.
func (s *Session) take(e event) {
	// Snapshot clones the full turn history. Only inspect slices under
	// the lock here, then use the scalar fields for routing and budget.
	s.mu.Lock()
	now := s.snap
	if now.State == Stopped || now.State == Stopping {
		s.mu.Unlock()
		return
	}
	own := e.SessionID == now.ID
	if !own && e.SessionID != "" && !slices.Contains(now.Agents, e.SessionID) {
		s.snap.Agents = append(s.snap.Agents, e.SessionID)
		s.touch()
	}
	s.mu.Unlock()

	data := e.Event.Data
	// DSH can start another turn for a background job or accept more
	// user input before settling. Earlier progress cannot answer it.
	if own {
		switch e.Event.Type {
		case "turn/start", "user/message", "tool/call":
			s.answer = ""
		}
	}
	switch e.Event.Type {
	case "turn/start":
		if !own {
			return
		}
		s.turn, s.prompted, s.quiet = true, false, 0
		s.update(func(now *Snapshot) { now.Background = 0 })
		held := s.held
		s.held = nil
		for _, text := range held {
			s.steer(text) // it may hold it again
		}
	case "turn/end":
		if !own {
			return
		}
		s.turn, s.end = false, data.Reason
		s.look()
	case "user/message":
		if text := string(data.Message.Content + data.Content); own && strings.Contains(text, saidMark) {
			s.owed, s.idle = true, true
		}
	case "assistant/message":
		if !s.replayed(e) {
			s.heard(strings.TrimSpace(string(data.Message.Content)), e.SessionID, data.Usage.TotalTokens)
		}
	case "tool/call":
		if s.exhausted() {
			s.update(func(now *Snapshot) { s.limitLocked(now) })
			return
		}
		s.used(e.SessionID, data.CallID, data.Name, data.Arguments, own)
		if data.Name == "bash" {
			s.observeCommand(data.CallID)
		}
	case "tool/result":
		for id, open := range s.asks {
			if open.step != nil && open.step.sessionID == e.SessionID && open.step.ID == data.Message.ToolCallID {
				s.withdrawPermission(id)
			}
		}
		var completed Step
		replay := false
		s.update(func(now *Snapshot) {
			for i := range now.Steps {
				if now.Steps[i].sessionID != e.SessionID || now.Steps[i].ID != data.Message.ToolCallID {
					continue
				}
				if now.Steps[i].Done {
					replay = true
				} else {
					now.Steps[i].Done, now.Steps[i].Failed = true, data.Message.IsError
					completed = now.Steps[i]
				}
			}
		})
		if !replay && completed.ID != "" && s.repeatedRead(completed, string(data.Message.Content)) {
			s.mu.Lock()
			if s.snap.State == Working && len(s.snap.Words) == s.passed {
				s.snap.Reason = ReasonRepeated
				s.stopLocked()
			}
			s.mu.Unlock()
		}
	case "todo/write":
		if own {
			s.update(func(now *Snapshot) {
				now.Todos = nil
				for _, todo := range data.Todos {
					now.Todos = append(now.Todos, Todo{todo.Content, todo.Status})
				}
			})
		}
	case "llm/retry":
		s.update(func(now *Snapshot) { now.Retrying = true })
	}
}

var justDone = regexp.MustCompile(`(?i)^\s*(?:已完成|已經完成|done|completed|finished)[。.!！]?\s*$`)

// heard is something dsh said.
func (s *Session) heard(text, sessionID string, tokens int) {
	s.update(func(now *Snapshot) {
		s.recordUsageLocked(now, sessionID, tokens)
		// A root text response can be the final answer. Let turn/end confirm
		// completion. The SDK guard blocks further calls immediately.
		if s.exhausted() && (sessionID != now.ID || text == "" || now.State == Asking) {
			s.limitLocked(now)
		}
		now.Retrying = false
		short := s.nudged && s.idle && sessionID == now.ID && len([]rune(text)) < 8
		if s.nudged && s.given != "" && sessionID == now.ID && justDone.MatchString(text) {
			s.answer = s.given // what goOn asks for
			return
		}
		if sessionID == now.ID {
			s.answer = ""
		}
		switch {
		case sessionID != now.ID || text == "":
		case short && strings.HasPrefix(text, "好的"):
			// The "ok" that goOn asks for: the user did not.
		default:
			s.answer = text
			now.Said = append(now.Said, Said{text, time.Now(), s.owed})
			s.owed = false
		}
	})
}

// The tools of dsh that the Snapshot shows otherwise than as steps.
const (
	planTool = "todo_write"
	askTool  = "ask_user_question"
)

// used is a tool dsh uses.
func (s *Session) used(sessionID, id, tool, input string, own bool) {
	if tool == planTool || tool == askTool {
		return
	}
	if own {
		s.idle = false
	}
	step := Step{sessionID: sessionID, ID: id, Tool: tool, Detail: detail(input, s.cfg.Dir), Input: input, Started: time.Now()}
	if tool == "voxt_browser" || tool == "voxt_computer" {
		var args struct{ Action string }
		step.Passive = json.Unmarshal([]byte(input), &args) == nil &&
			(args.Action == "read" || tool == "voxt_browser" && args.Action == "open")
	}
	s.update(func(now *Snapshot) {
		now.Retrying = false
		now.Steps = append(now.Steps, step)
	})
}

// detailKeys are the arguments that say best what a tool does.
var detailKeys = []string{"command", "file_path", "path", "url", "query", "queries", "pattern", "description", "name"}

// detail is the main argument of a tool on one line: a file of dir by its
// path from there, a command without its "cd" into dir.
func detail(input, dir string) string {
	var args map[string]any
	_ = json.Unmarshal([]byte(input), &args) // what is no object shows as it is
	text := input
	for _, key := range detailKeys {
		value := args[key]
		if list, ok := value.([]any); ok && len(list) > 0 {
			value = list[0]
		}
		if one, ok := value.(string); ok && one != "" {
			text = one
			break
		}
	}
	for _, quote := range []string{"", `"`, "'"} {
		text = strings.TrimPrefix(text, "cd "+quote+dir+quote+" && ")
	}
	line := []rune(strings.Join(strings.Fields(strings.ReplaceAll(text, dir+"/", "")), " "))
	if len(line) > 120 {
		line = append(line[:119], '…')
	}
	return string(line)
}

// Invalidate queued clicks as well as the visible prompt.
func (s *Session) withdrawPermission(id string) {
	delete(s.asks, id)
	s.mu.Lock()
	defer s.mu.Unlock()
	if i := slices.IndexFunc(s.snap.Asks, func(a Ask) bool { return a.ID == id }); i >= 0 {
		s.dropLocked(i)
	}
}

// askPermission shows a permission dsh wants. One for a step that cannot
// be shown is refused: nobody should allow what they cannot read.
func (s *Session) askPermission(p *process, m incoming) {
	if len(m.ID) == 0 || string(m.ID) == "null" {
		return
	}
	for id, open := range s.asks {
		if open.p == p && bytes.Equal(open.rpc, m.ID) {
			// Only an identical retransmission may keep the pending decision.
			if open.step == nil || !bytes.Equal(open.params, m.Params) {
				s.withdrawPermission(id)
				p.reply(m.ID, allowed(false))
			}
			return
		}
	}
	var want struct {
		SessionID, CallID, ToolName string
		Reason                      json.RawMessage
	}
	if json.Unmarshal(m.Params, &want) != nil || want.CallID == "" {
		p.reply(m.ID, allowed(false))
		return
	}
	now := s.Snapshot()
	steps := now.Steps
	// Separate agents can reuse a call ID. Never guess which step is awaiting permission.
	i := -1
	for j, step := range steps {
		if step.ID != want.CallID || step.Done {
			continue
		}
		if i >= 0 {
			p.reply(m.ID, allowed(false))
			return
		}
		i = j
	}
	if i < 0 || (want.ToolName != "" && want.ToolName != steps[i].Tool) || !json.Valid([]byte(steps[i].Input)) {
		p.reply(m.ID, allowed(false))
		return
	}
	step := steps[i]
	if want.SessionID != "" && want.SessionID != step.sessionID {
		p.reply(m.ID, allowed(false))
		return
	}
	// Each page gets its own one-call decision, never a session grant.
	if want.SessionID != "" && want.ToolName != "" && step.ListsPlugins() {
		state := s.Snapshot().State
		if state == Working || state == Asking {
			p.reply(m.ID, allowed(true))
		}
		return
	}
	if s.cfg.Approve && (step.Tool == "edit" || step.Tool == "write") {
		if _, err := approvalPath(step); err != nil {
			s.backupErr = &turnError{ReasonPath, err.Error()}
			p.reply(m.ID, allowed(false))
			return
		}
	}
	ask := Ask{Step: step, Matched: want.SessionID != "" && want.SessionID == now.ID && want.ToolName != ""}
	if step.Tool == "voxt_browser" {
		var reason string
		if !s.cfg.Computer || want.SessionID == "" || want.ToolName != step.Tool || json.Unmarshal(want.Reason, &reason) != nil {
			p.reply(m.ID, allowed(false))
			return
		}
		if s.cfg.BrowserLabels["extension"] == "true" {
			// Only route to the extension. Chrome must approve the task in its
			// popup before opening a tab or reading its pinned document.
			action, u := ask.browserTarget()
			route := reason == "voxt-extension-action" && ask.Matched && now.State == Working && len(now.Asks) == 0 &&
				(action == "open" || action == "read") && u.Scheme == "https" && u.Port() == "" && u.RawQuery == "" && !u.ForceQuery &&
				(u.Fragment == "" || u.Fragment == "inbox")
			p.reply(m.ID, allowed(route))
			return
		}
		if !ask.browserReason(reason) {
			p.reply(m.ID, allowed(false))
			return
		}
		if !ask.BrowserRead && requestedBrowserOpen(now, step) {
			p.reply(m.ID, allowed(true))
			return
		}
	}
	if step.Tool == "voxt_computer" {
		var reason string
		validCall := s.cfg.Computer && want.SessionID != "" && want.ToolName == step.Tool
		const appPrompt = "voxt-session:Allow computer use to launch if needed, read, capture, and control "
		if !validCall || json.Unmarshal(want.Reason, &reason) != nil {
			p.reply(m.ID, allowed(false))
			return
		}
		if reason == "voxt-mail-read" {
			var args struct{ App, Action string }
			if !ask.Matched || json.Unmarshal([]byte(step.Input), &args) != nil || args.App != "com.apple.mail" || args.Action != "read" {
				p.reply(m.ID, allowed(false))
				return
			}
			ask.MailRead = true
			reason = "voxt-action"
		}
		if reason != "voxt-action" && !strings.HasPrefix(reason, appPrompt) {
			p.reply(m.ID, allowed(false))
			return
		}
		ask.ComputerConsent = strings.TrimPrefix(reason, "voxt-session:")
	}
	s.ask(ask, asked{p: p, rpc: m.ID, params: m.Params, step: &step})
}

func (s *Session) askQuestions(p *process, m incoming) {
	var want struct {
		RequestID string
		Questions []struct {
			ID, Question string
			Options      []struct{ Label, Description string }
		}
	}
	cancel := func() { _ = p.reply(m.ID, map[string]bool{"cancelled": true}) }
	if json.Unmarshal(m.Params, &want) != nil || len(want.Questions) == 0 {
		cancel()
		return
	}
	var ask Ask
	seen := make(map[string]bool)
	for _, q := range want.Questions {
		if q.ID == "" || seen[q.ID] || strings.TrimSpace(q.Question) == "" {
			cancel()
			return
		}
		seen[q.ID] = true
		one := Question{ID: q.ID, Text: q.Question}
		for _, o := range q.Options {
			one.Options = append(one.Options, Option{o.Label, o.Description})
		}
		ask.Questions = append(ask.Questions, one)
	}
	s.ask(ask, asked{p: p, rpc: m.ID, request: want.RequestID})
}

func (s *Session) ask(ask Ask, open asked) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.snap.State != Working && s.snap.State != Asking {
		return // a question in flight when the task ended
	}
	// A resumed conversation can still have a click queued for the old process.
	ask.ID = rand.Text()
	s.asks[ask.ID] = open
	s.snap.State = Asking
	s.snap.Asks = append(s.snap.Asks, ask)
	s.touch()
}

// dropLocked takes ask i off the Snapshot.
func (s *Session) dropLocked(i int) {
	s.snap.Asks = slices.Delete(slices.Clone(s.snap.Asks), i, i+1)
	if len(s.snap.Asks) == 0 && s.snap.State == Asking {
		s.snap.State = Working
	}
	s.touch()
}

// reply sends the answer to an ask.
func (s *Session) reply(id string, result any) bool {
	a, ok := s.asks[id]
	// Stop marks the turn immediately, before its worker can clear the asks.
	// A queued answer must not wake the model ahead of cancellation.
	if !ok || s.Snapshot().State == Stopping {
		return false
	}
	delete(s.asks, id)
	return a.p.reply(a.rpc, result) == nil
}

// drop forgets the open asks: dsh waits for them no more.
func (s *Session) drop() {
	clear(s.asks)
	s.update(func(now *Snapshot) { now.Asks = nil })
}
