//go:build !windows

// Package fakedsh stands in for the dsh runtime in tests: it speaks the
// SDK protocol and the plugin's socket, and does what the
// first word of a request names (Run). A test program runs it in TestMain
// when Env is set, and gives itself as harness.Config.Command.
package fakedsh

import (
	"bufio"
	"encoding/json"
	"fmt"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"syscall"
	"time"
)

// Env makes a test program the fake.
const Env = "FAKE_DSH"

type agent struct {
	mu      sync.Mutex // of all below and of stdout
	session string
	turns   int
	turn    bool
	said    []string // steered, not read yet
	asked   bool
	job     bool
	backup  bool
	deaf    bool
	page    *exec.Cmd
	heard   []string // every request and steer, for "recall"
	prompts []string // waiting for a turn
}

// Run is the runtime until its stdin ends. What the request's first word
// makes it do:
//
//	work        says "I begin" and uses a tool until something is said or
//	            it is stopped
//	ask         asks "Which city?" (Paris, Rome)
//	permit      wants a permission
//	version     asks to save an existing file if backups are enabled
//	background  leaves a command running, whose end starts a turn
//	            ("background hold" runs until cancelled)
//	planned     as work, after reporting a partially completed plan
//	delegate    has a subagent, whose conversation has the name that follows
//	serve       starts a program that goes on by itself
//	fail        ends its turn with the HTTP status that follows
//	chatter     writes a line of 1 MB on stderr
//	deafen      answers, and its plugin answers no more
//	die         exits
//	recall      says all it was given
//	(other)     says "did: " and the words
func Run() {
	if os.Getenv(Env) == "served" {
		fmt.Println("ready")
		<-time.After(time.Minute) // or until it is killed
		return
	}
	a := &agent{}
	patch, _ := os.ReadFile(os.Args[len(os.Args)-1])
	if found := regexp.MustCompile("socket: (.+), home: ").FindSubmatch(patch); found != nil {
		var socket string
		if json.Unmarshal(found[1], &socket) == nil {
			if l, err := net.Listen("unix", socket); err == nil {
				go a.serve(l)
			}
		}
	}
	lines := bufio.NewScanner(os.Stdin)
	lines.Buffer(nil, 1<<20)
	for lines.Scan() {
		var m struct {
			ID     any
			Method string
			Params struct {
				SessionID     string
				ContentBlocks []struct{ Text string }
			}
			Result struct {
				Outcome   string
				Cancelled bool
				Answers   []struct {
					Selected []string
					Custom   string
				}
			}
		}
		_ = json.Unmarshal(lines.Bytes(), &m)
		a.mu.Lock()
		switch m.Method {
		case "session/prompt":
			a.session = m.Params.SessionID
			_ = os.WriteFile(stored(a.session), nil, 0o600)
			a.send(map[string]any{"id": m.ID, "result": map[string]any{}})
			a.prompts = append(a.prompts, m.Params.ContentBlocks[0].Text)
			a.next()
		case "session/resume":
			a.session = m.Params.SessionID
			if a.session == "stuck" {
				os.Exit(1)
			}
			if _, err := os.Stat(stored(a.session)); err != nil {
				a.send(map[string]any{"id": m.ID, "error": map[string]any{"code": 1, "message": fmt.Sprintf("session %q not found", a.session)}})
				break
			}
			a.send(map[string]any{"id": m.ID, "result": map[string]any{}})
		case "": // an answer to what it asked
			a.asked = false
			switch r := m.Result; {
			case m.ID == "p1":
				a.say(r.Outcome)
			case r.Cancelled && len(a.said) > 0:
				words := a.read()
				a.tool()
				a.say("you said: " + words)
			case r.Cancelled:
				a.say("you skipped it")
			case len(r.Answers[0].Selected) > 0:
				a.say("you chose: " + r.Answers[0].Selected[0])
			default:
				a.say("you wrote: " + r.Answers[0].Custom)
			}
			a.end("completed", 0)
		default:
			a.send(map[string]any{"id": m.ID, "result": map[string]any{}})
			if m.Method == "shutdown" {
				if a.page != nil {
					_ = a.page.Process.Kill() // dsh ends its commands
				}
				os.Exit(0)
			}
		}
		a.mu.Unlock()
	}
}

// stored is the file of a conversation, which dsh keeps from its first
// request on.
func stored(id string) string { return filepath.Join(os.Getenv("DSH_HOME"), "fake-"+id) }

func (a *agent) send(m map[string]any) {
	b, _ := json.Marshal(m)
	fmt.Println(string(b))
}

func (a *agent) event(kind string, data any) {
	a.send(map[string]any{"method": "session.event", "params": map[string]any{"sessionId": a.session, "event": map[string]any{"type": kind, "data": data}}})
}

func message(text string) map[string]any {
	return map[string]any{"message": map[string]any{"content": []any{map[string]any{"type": "text", "text": text}}}, "usage": map[string]any{"totalTokens": 10}}
}

func (a *agent) say(text string) { a.event("assistant/message", message(text)) }

func (a *agent) tool() {
	a.event("tool/call", map[string]any{"callId": fmt.Sprint("c", a.turns), "name": "bash", "arguments": `{"command":"make it"}`})
}

func (a *agent) end(kind string, status int) {
	a.turn, a.said = false, nil
	a.event("turn/end", map[string]any{"reason": map[string]any{"kind": kind, "error": map[string]any{"message": "in dsh's words", "status": status}}})
	a.next()
}

// read is what was steered, which dsh shows as messages of the user's.
func (a *agent) read() string {
	text := strings.Join(a.said, " ")
	a.event("user/message", message(text))
	a.said = nil
	return quoted(text)
}

// quoted is what the user said, without what goes around it.
func quoted(text string) string {
	_, after, _ := strings.Cut(text, "「")
	words, _, _ := strings.Cut(after, "」")
	return words
}

// next starts a turn for the next request.
func (a *agent) next() {
	if a.turn || len(a.prompts) == 0 {
		return
	}
	text := a.prompts[0]
	a.prompts = a.prompts[1:]
	a.heard = append(a.heard, text)
	a.turn = true
	a.turns++
	a.event("turn/start", map[string]any{})
	a.event("user/message", message(text))
	words, _, _ := strings.Cut(text, "\n\nYou run a task for a user of Voxt")
	words = words[strings.LastIndex("\n\n"+words, "\n\n"):] // without what goes before them
	first, rest, _ := strings.Cut(strings.TrimSpace(words), " ")
	switch {
	case strings.HasPrefix(text, "[如果你刚才停下"):
		if strings.Contains(strings.Join(a.heard, " "), "wait a moment") {
			a.say("好的。")
			break
		}
		if strings.Contains(strings.Join(a.heard, " "), "add a title") {
			a.say("已完成。")
			break
		}
		a.tool()
		a.say("the rest is done")
	case first == "work" || first == "planned":
		if first == "planned" {
			a.event("todo/write", map[string]any{"todos": []map[string]string{
				{"content": "read private notes", "status": "completed"},
				{"content": "write a report", "status": "in_progress"},
				{"content": "review", "status": "pending"},
			}})
		}
		a.say("I begin")
		a.tool()
		return
	case first == "ask":
		a.asked = true
		a.send(map[string]any{"id": "q1", "method": "user-question/ask", "params": map[string]any{"requestId": "r1", "questions": []any{map[string]any{
			"id": "city", "question": "Which city?", "options": []any{map[string]any{"label": "Paris"}, map[string]any{"label": "Rome", "description": "warmer"}}}}}})
		return
	case first == "version":
		if a.backup {
			a.send(map[string]any{"method": "voxt/backup", "params": map[string]string{"id": "copy", "path": rest}})
			return
		}
		a.say("off")
	case first == "plugin":
		id := fmt.Sprint("c", a.turns)
		a.event("tool/call", map[string]any{"callId": id, "name": "plugin_manager", "arguments": rest})
		a.send(map[string]any{"id": "p1", "method": "approval/request", "params": map[string]any{"sessionId": a.session, "callId": id, "toolName": "plugin_manager", "reason": "plugin_manager list_plugins"}})
		return
	case first == "permit":
		if rest == "" {
			a.tool()
		} else {
			body, _ := json.Marshal(map[string]string{"file_path": rest})
			a.event("tool/call", map[string]any{"callId": fmt.Sprint("c", a.turns), "name": "edit", "arguments": string(body)})
		}
		a.send(map[string]any{"id": "p1", "method": "approval/request", "params": map[string]any{"callId": fmt.Sprint("c", a.turns)}})
		return
	case first == "background":
		a.job = true
		a.say("it builds")
		if rest == "hold" {
			break
		}
		time.AfterFunc(600*time.Millisecond, func() {
			a.mu.Lock()
			defer a.mu.Unlock()
			if a.job {
				a.job = false
				a.prompts = append(a.prompts, "the build ended")
				a.next()
			}
		})
	case first == "delegate":
		own := a.session
		a.session = rest
		a.say("a subagent's")
		a.say("a subagent's")
		a.session = own
		a.say("it is done")
	case first == "serve":
		page := exec.Command(os.Args[0])
		page.Env = append(os.Environ(), Env+"=served")
		page.SysProcAttr = &syscall.SysProcAttr{Setpgid: true} // as dsh does
		if rest == "system" || rest == "isolated" {
			page = exec.Command("/bin/sleep", "60")
			if rest == "isolated" {
				page.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
			}
			page.Env = []string{"PATH=/bin"}
		} else if rest == "supervised" {
			// The launcher exits. Only the worker exposes the marker, and
			// its shell will restart it once if we miss the supervisor.
			page = exec.Command("/bin/sh", "-c", `/bin/sh -c '
				echo $$
				for attempt in 1 2; do VOXT_DSH="$MARK" "$0"; done
			' "$0" &`, os.Args[0])
			page.Env = []string{"MARK=" + os.Getenv("VOXT_DSH"), Env + "=served"}
			page.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
			pipe, err := page.StdoutPipe()
			if err != nil || page.Start() != nil {
				panic("start supervisor")
			}
			out := bufio.NewScanner(pipe)
			out.Scan()
			pid := out.Text()
			if !out.Scan() || out.Text() != "ready" || page.Wait() != nil {
				panic("supervisor did not start a worker")
			}
			a.say(pid)
			a.tool()
			return
		} else if rest == "hold" {
			page.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
		}
		a.page = page
		_ = page.Start()
		go page.Wait()
		if rest == "hold" || rest == "system" || rest == "isolated" {
			a.say(fmt.Sprint(page.Process.Pid))
			a.tool()
			return
		}
		a.say("it is served")
	case first == "fail":
		status := 0
		_, _ = fmt.Sscan(rest, &status)
		a.end("error", status)
		return
	case first == "chatter":
		fmt.Fprintln(os.Stderr, strings.Repeat("x", 1<<20))
		a.say("it is said")
	case first == "deafen":
		a.deaf = true
		a.say("it is done")
	case first == "die":
		fmt.Fprintln(os.Stderr, "out of memory")
		os.Exit(3)
	case first == "recall":
		a.say(strings.Join(a.heard, "\n=\n"))
	default:
		a.say("did: " + words)
	}
	a.end("completed", 0)
}

// serve is the plugin.
func (a *agent) serve(l net.Listener) {
	for {
		c, err := l.Accept()
		if err != nil {
			return
		}
		go func() {
			defer c.Close()
			var m struct{ Method, Text string }
			_ = json.NewDecoder(c).Decode(&m)
			a.mu.Lock()
			defer a.mu.Unlock()
			if m.Method == "steer" && quoted(m.Text) == "lose acknowledgement" {
				a.heard = append(a.heard, m.Text)
				a.end("completed", 0)
				return // accepted, then disconnected before replying
			}
			if a.deaf {
				return
			}
			was, jobs := "idle", []string{}
			if a.turn {
				was = "running"
			}
			if a.job {
				jobs = append(jobs, "j1")
			}
			if m.Method == "cancel" {
				_ = json.NewEncoder(c).Encode(map[string]bool{"cancelling": true})
			}
			_ = json.NewEncoder(c).Encode(map[string]any{"ok": m.Method != "steer" || a.turn, "was": was, "jobs": jobs})
			switch {
			case m.Method == "versions":
				a.backup = m.Text == "true"
			case m.Method == "saved" && a.turn:
				a.say(m.Text)
				a.end("completed", 0)
			case m.Method == "steer" && a.turn:
				a.said = append(a.said, m.Text)
				a.heard = append(a.heard, m.Text)
				if a.asked {
					return // read once the question is out of the way
				}
				switch words := a.read(); words {
				case "how far?", "wait a moment", "add a title":
					a.say("half way")
				default:
					a.say("all right")
					a.tool()
					a.say("did: " + words)
				}
				a.end("completed", 0)
			case m.Method == "cancel":
				a.job, a.asked = false, false
				if a.turn {
					a.end("aborted", 0)
				}
			}
		}()
	}
}
