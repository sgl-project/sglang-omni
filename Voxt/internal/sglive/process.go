package sglive

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os/exec"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"
)

const (
	// stopWait is how long a gateway has to end by itself after its input
	// ended. It needs at most 4.5 s (EXIT_LIMIT_S of gateway/supervised.py).
	stopWait = 5 * time.Second
	// termWait is how long it has after SIGTERM. It releases what it holds
	// on both, and only SIGKILL leaves that to the helper.
	termWait = 2 * time.Second

	mostOutput = 2048 // bytes kept of what a gateway writes

	// failedRequest starts a line on standard error that says why a request failed
	// (LOG_PREFIX of gateway/session/failures.py), and micChange one that says who
	// turned the microphone on or off (MIC_LOG_PREFIX of gateway/session/bar_control.py).
	// Only these go to the log while SGLive runs: the other lines can hold what the
	// user said.
	failedRequest = "SGLive could not do a request: "
	micChange     = "SGLive microphone: "
)

// startLine is the first line on the gateway's standard input, and the only
// way that its secrets take.
type startLine struct {
	Token string `json:"token"`
	Key   string `json:"key"`
	// Request is left out for a server that takes SGLang's own fields.
	Request    *RequestShape `json:"request,omitempty"`
	ASRBaseURL string        `json:"asr_base_url,omitempty"`
}

// Run is one run of the gateway. It lives while its input is open, so it also
// ends when Voxt crashes.
type Run struct {
	cmd      *exec.Cmd
	owner    atomic.Pointer[Gateway] // who hears of it; nil until begin
	secrets  []string
	out      lines
	errs     tail
	requests lines         // the errors again, for the lines of failed requests
	ready    chan int      // gets the port once
	exited   chan struct{} // closed when it exited (exitErr set)
	exitErr  error
	gone     chan struct{} // closed after that, once Gateway.Ended returned

	mu      sync.Mutex // held during a write, so that lines stay whole and in order
	input   io.WriteCloser
	stopped bool // Voxt ended the input
}

// spawn starts a process that loads its libraries and then waits for begin.
func (g Gateway) spawn(model Model) (*Run, error) {
	r := &Run{cmd: g.command(context.Background(), g.arguments(model)...),
		ready: make(chan int, 1), exited: make(chan struct{}), gone: make(chan struct{})}
	r.out.each = func(line []byte) {
		if g := r.owner.Load(); g != nil {
			r.said(line, *g)
		}
	}
	r.requests.each = func(line []byte) {
		g := r.owner.Load()
		if g == nil {
			return
		}
		if bytes.HasPrefix(line, []byte(failedRequest)) {
			g.log("warning", r.scrub(string(line)))
		} else if bytes.HasPrefix(line, []byte(micChange)) {
			g.log("debug", string(line))
		}
	}
	r.cmd.Stdout, r.cmd.Stderr = &r.out, io.MultiWriter(&r.errs, &r.requests)
	var err error
	if r.input, err = r.cmd.StdinPipe(); err != nil {
		return nil, err
	}
	if err := r.cmd.Start(); err != nil {
		return nil, err
	}
	go func() {
		r.exitErr = r.cmd.Wait()
		r.mu.Lock() // begin sees either this end or nothing of it
		close(r.exited)
		r.mu.Unlock()
		if g := r.owner.Load(); g != nil {
			pid := r.cmd.Process.Pid
			g.log("info", fmt.Sprintf("SGLive ended (process %d): %s", pid, r.cmd.ProcessState))
			if g.Ended != nil {
				g.Ended(pid)
			}
		}
		close(r.gone)
	}()
	return r, nil
}

// begin gives the process its first line, without which it cannot act, and
// reports whether it was still there.
func (r *Run) begin(g Gateway, start startLine) bool {
	r.mu.Lock()
	select {
	case <-r.exited:
		r.mu.Unlock()
		return false
	default:
	}
	r.secrets = []string{start.Token, start.Key, start.ASRBaseURL}
	r.owner.Store(&g)
	r.mu.Unlock()
	pid := r.cmd.Process.Pid
	g.log("info", fmt.Sprintf("SGLive started (process %d)", pid))
	if g.Started != nil {
		g.Started(pid)
	}
	r.send(start) // if it is gone by now, waitReady says so
	return true
}

func (g Gateway) log(level, message string) {
	if g.Log != nil {
		g.Log(level, message)
	}
}

// send writes one line. A gateway that is gone or going takes no more.
func (r *Run) send(line any) {
	data, err := json.Marshal(line)
	if err != nil {
		panic(err) // plain data
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if !r.stopped {
		_, _ = r.input.Write(append(data, '\n'))
	}
}

// SetMic turns the microphone on or off, as a click on the bar's icon.
func (r *Run) SetMic(on bool) { r.send(map[string]bool{"mic": on}) }

// SetHold keeps all sound from SGLive while Voxt records for itself.
func (r *Run) SetHold(on bool) { r.send(map[string]bool{"hold": on}) }

// SayStarted makes the bar say for a moment that SGLive has started.
func (r *Run) SayStarted() { r.send(map[string]bool{"started": true}) }

// SetRawMic makes the microphone open without echo cancellation, which macOS
// applies to the whole device: it makes what Voxt records at that time quiet.
func (r *Run) SetRawMic(on bool) { r.send(map[string]bool{"raw_mic": on}) }

// StopTask stops what SGLive does.
func (r *Run) StopTask() { r.send(map[string]bool{"stop": true}) }

// StopTaskOrSetMic stops a task that runs, or else does what SetMic does. The
// gateway decides, because only it knows at once whether one runs.
func (r *Run) StopTaskOrSetMic(on bool) { r.send(map[string]bool{"stop_or_mic": on}) }

// said takes a line of the gateway's output.
func (r *Run) said(line []byte, g Gateway) {
	var event struct {
		Event  string `json:"event"`
		Action string `json:"action"`
		Port   int    `json:"port"`
		Active bool   `json:"active"`
	}
	if json.Unmarshal(line, &event) != nil {
		return
	}
	switch {
	case event.Event == "ready" && event.Port > 0:
		select {
		case r.ready <- event.Port:
		default:
		}
	case event.Event == "captions" && g.Captions != nil:
		switch event.Action {
		case "show", "hide", "top", "bottom":
			g.Captions(event.Action)
		}
	case event.Event == "mic" && g.Mic != nil:
		g.Mic(event.Active)
	case event.Event == "typing" && g.Typing != nil:
		g.Typing(event.Active)
	}
}

func (r *Run) waitReady(ctx context.Context, wait time.Duration) error {
	timer := time.NewTimer(wait)
	defer timer.Stop()
	select {
	case <-r.ready:
		return nil
	case <-r.exited:
		return r.end()
	case <-timer.C:
		return fmt.Errorf("sglive: %w (%v): %s", ErrNotReady, wait, r.scrub(r.errs.String()))
	case <-ctx.Done():
		return fmt.Errorf("sglive: %w", ctx.Err())
	}
}

// end is why the run exited: nil when Voxt stopped it, ErrClosed when the user
// closed the bar, else ErrEnded with what it wrote last. It needs exited.
func (r *Run) end() error {
	r.mu.Lock()
	stopped := r.stopped
	r.mu.Unlock()
	switch {
	case stopped:
		return nil
	case r.exitErr == nil:
		return ErrClosed
	}
	return fmt.Errorf("sglive: %w (%s): %s", ErrEnded, r.cmd.ProcessState, r.scrub(r.errs.String()))
}

// Wait returns once the process is gone, with the reason (end).
func (r *Run) Wait() error {
	<-r.gone
	return r.end()
}

// scrub takes the secrets out of text. A shorter key is a placeholder of a
// server without keys, and could be part of a word.
func (r *Run) scrub(text string) string {
	for _, secret := range r.secrets {
		if len(secret) >= 8 {
			text = strings.ReplaceAll(text, secret, "…")
		}
	}
	return text
}

// Stop ends the process and returns once it is gone.
func (r *Run) Stop() {
	r.closeInput()
	if !r.exits(stopWait) {
		// An error says that it is gone, or that this is Windows, which has no SIGTERM.
		if err := r.cmd.Process.Signal(syscall.SIGTERM); err != nil || !r.exits(termWait) {
			_ = r.cmd.Process.Kill() // an error says that it is gone
		}
	}
	<-r.gone
}

// Discard ends a run that did nothing yet, so that it holds no key. It does
// nothing to one that is gone.
func (r *Run) Discard() {
	r.closeInput()
	_ = r.cmd.Process.Kill()
	<-r.gone
}

func (r *Run) closeInput() {
	r.mu.Lock()
	defer r.mu.Unlock()
	if !r.stopped {
		select {
		case <-r.exited: // it went first, and end says how
		default:
			r.stopped = true
		}
		_ = r.input.Close()
	}
}

func (r *Run) exits(within time.Duration) bool {
	timer := time.NewTimer(within)
	defer timer.Stop()
	select {
	case <-r.exited:
		return true
	case <-timer.C:
		return false
	}
}

// lines hands on each line written to it. The rest of a line that is too long is
// dropped.
type lines struct {
	each func(line []byte)
	line []byte
	over bool
}

func (w *lines) Write(b []byte) (int, error) {
	for rest := b; len(rest) > 0; {
		part, after, ended := bytes.Cut(rest, []byte{'\n'})
		rest = after
		w.over = w.over || len(w.line)+len(part) > mostOutput
		if !w.over {
			w.line = append(w.line, part...)
		}
		if ended {
			if !w.over {
				w.each(w.line)
			}
			w.line, w.over = w.line[:0], false
		}
	}
	return len(b), nil
}

// tail keeps the end of what is written to it, from the start of a line: half a
// key would not be recognised.
type tail struct {
	mu   sync.Mutex
	text []byte
	cut  bool
}

func (w *tail) Write(b []byte) (int, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	w.text = append(w.text, b...)
	if over := len(w.text) - mostOutput; over > 0 {
		w.text, w.cut = w.text[over:], true
	}
	return len(b), nil
}

func (w *tail) String() string {
	w.mu.Lock()
	defer w.mu.Unlock()
	text := string(w.text)
	if w.cut {
		_, text, _ = strings.Cut(text, "\n")
	}
	return strings.Join(strings.Fields(text), " ")
}

// Why a gateway that Voxt starts is not there. The rest of an error says more.
var (
	ErrNotReady = errors.New("SGLive was not ready in time")
	ErrEnded    = errors.New("SGLive ended")
	ErrClosed   = errors.New("sglive: the user closed the bar")
)
