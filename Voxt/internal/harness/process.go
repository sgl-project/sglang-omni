package harness

import (
	"bufio"
	"context"
	"crypto/rand"
	"embed"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/privatefile"
)

// The plugin uses private APIs for interrupting a running turn.
//
//go:embed plugin/windows.mjs plugin/index.mjs plugin/originals.mjs plugin/approval.mjs plugin/known.mjs plugin/computer.mjs
//go:embed plugin/browser-extension.mjs plugin/browser.mjs plugin/browser-page.mjs plugin/browser-pipe.mjs plugin/browser-profile.mjs plugin/browser-world.js plugin/marker.mjs
var plugin embed.FS

const (
	startWait = 2 * time.Minute // each step of the start, which a busy computer makes slow: over 30 seconds at a load of 50
	closeWait = 3 * time.Second // each step of the end
	// TaskModel is the model requested from the official DeepSeek provider.
	TaskModel = "deepseek-v4-flash"
	// CompatibleKeyEnv is separate from the official account and its balance checks.
	CompatibleKeyEnv   = "VOXT_TASK_KEY"
	compatibleProvider = "voxt-task"
)

// process is a running dsh.
type process struct {
	*conn
	id       string // of its conversation: the Snapshot's once dsh took a request, which is when dsh stores it
	cmd      *exec.Cmd
	job      processJob // contains children on Windows, even after the parent exits
	stdin    io.Closer
	resumed  bool   // it goes on with an earlier conversation, whose content the plugin did not see
	versions bool   // the plugin is waiting for a backup before each edit
	dir      string // the plugin, the patch that loads it and its socket
	exited   chan struct{}
	baseline atomic.Pointer[children] // services at the start of this request
	observed atomic.Pointer[children] // commands seen while their parent was alive
	existing map[int]bool             // POSIX sessions that predate the first request

	mu   sync.Mutex
	tail []string // of its stderr
}

// startedBy marks dsh and, by inheritance, all that it starts.
const startedBy = "VOXT_DSH="

// open starts dsh and opens the conversation, unless it runs.
func (s *Session) open() error {
	if s.p != nil {
		return nil
	}
	s.mu.Lock()
	if s.closing != 0 || s.snap.State == Stopping {
		s.mu.Unlock()
		return ErrStopping
	}
	ctx, cancel := context.WithTimeoutCause(context.Background(), s.startWait, errors.New("DeepSeek Harness did not start"))
	s.cancelStart = cancel
	s.mu.Unlock()
	defer func() {
		cancel()
		s.mu.Lock()
		s.cancelStart = nil
		s.mu.Unlock()
	}()
	if runtime.GOOS == "windows" {
		if err := checkBackupPath(s.cfg.Dir, true); err != nil {
			return err
		}
	}
	var p *process
	p, err := startProcess(ctx, s.cfg,
		func(m incoming) { s.do(func() { s.handle(p, m) }) },
		func() { s.do(func() { s.ended(p) }) })
	if err != nil {
		return err
	}
	s.mu.Lock()
	s.started = p
	s.mu.Unlock()
	provider, model := "deepseek-official", TaskModel
	if s.cfg.BaseURL != "" {
		provider, model = compatibleProvider, s.cfg.Model
	}
	err = p.call(ctx, "initialize", map[string]any{
		"cwd": s.cfg.Dir, "provider": provider, "model": model,
		"approvalRequests": true, "capabilities": map[string]any{"userQuestions": true},
	})
	// The SDK can finish initialization even if a plugin failed to load.
	// Check before resuming a conversation or sending any user text.
	if err == nil && (runtime.GOOS == "darwin" || runtime.GOOS == "windows") {
		if reply, e := p.plugin(2*time.Second, "privacy", "", ""); e != nil || !reply.OK {
			err = errors.New("task file protection is unavailable")
		}
	}
	id := s.Snapshot().ID
	switch {
	case err != nil:
	case id == "":
		id = "voxt-" + rand.Text()
	default:
		// A failed resume must never turn "continue" into a new conversation.
		err = p.call(ctx, "session/resume", map[string]any{"sessionId": id})
		p.resumed = true
	}
	p.id = id
	_, versionErr := VersionDir(s.cfg.Home, id)
	s.update(func(now *Snapshot) { now.HasVersions = versionErr == nil })
	if err != nil {
		err = fmt.Errorf("%w %s", err, p.stderr())
		if ctx.Err() != nil {
			p.kill(syscall.SIGKILL)
		}
		p.close()
		return err
	}
	s.p, s.turn, s.prompted, s.held = p, false, false, nil
	return nil
}

// startProcess starts the runtime; handle gets its messages in order and
// ended is called once it is gone.
func startProcess(ctx context.Context, cfg Config, handle func(incoming), ended func()) (*process, error) {
	if len(cfg.Command) == 0 {
		return nil, ErrNotInstalled
	}
	if cfg.Verify != nil {
		if err := cfg.Verify(ctx, cfg.Command[len(cfg.Command)-1]); err != nil {
			return nil, err
		}
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	dir, patch, err := pluginDir(cfg)
	if err != nil {
		_ = os.RemoveAll(dir)
		return nil, err
	}
	command, desktop := desktopInvocation(cfg.Command)
	args := append(slices.Clone(command[1:]), "--profile", "sdk", "--patch", patch)
	cmd := exec.Command(command[0], args...)
	cmd.Dir = cfg.Dir
	cmd.Env = append(environ(cfg), startedBy+dir)
	if desktop {
		cmd.Env = append(cmd.Env, "ELECTRON_RUN_AS_NODE=1")
	}
	cmd.SysProcAttr = newSession() // keep task services separate from the user’s processes
	stdin, err1 := cmd.StdinPipe()
	stdout, err2 := cmd.StdoutPipe()
	stderr, err3 := cmd.StderrPipe()
	if err := errors.Join(err1, err2, err3); err != nil {
		_ = os.RemoveAll(dir)
		return nil, err
	}
	if err := cmd.Start(); err != nil {
		_ = os.RemoveAll(dir)
		if errors.Is(err, os.ErrNotExist) {
			return nil, ErrNotInstalled
		}
		return nil, err
	}
	p := &process{conn: newConn(stdin), cmd: cmd, stdin: stdin, dir: dir, exited: make(chan struct{})}
	// The SDK receives no initialization, prompt or model input unless it is contained.
	p.job, err = attachJob(cmd.Process.Pid)
	if err != nil {
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		_ = os.RemoveAll(dir)
		return nil, fmt.Errorf("isolate task: %w", err)
	}
	var pipes sync.WaitGroup
	pipes.Go(func() {
		if err := p.read(stdout, handle); err != nil {
			p.kill(syscall.SIGKILL) // it would wait for ever on a full pipe
		}
	})
	pipes.Go(func() {
		for lines := bufio.NewScanner(stderr); lines.Scan(); {
			p.mu.Lock()
			p.tail = append(p.tail, lines.Text())
			p.tail = p.tail[max(0, len(p.tail)-8):]
			p.mu.Unlock()
		}
		_, _ = io.Copy(io.Discard, stderr) // after a line too long to keep: it would wait on a full pipe
	})
	go func() {
		pipes.Wait() // Wait closes the pipes
		_ = cmd.Wait()
		if p.job != nil {
			p.job.close()
		}
		_ = os.RemoveAll(dir)
		close(p.exited)
		ended()
	}()
	return p, nil
}

// pluginDir makes a folder only this user reads, with the plugin and the
// patch that loads it. Its path is short: a socket's holds 104 bytes.
func pluginDir(cfg Config) (dir, patch string, err error) {
	if (cfg.BaseURL == "") != (cfg.Model == "") {
		return "", "", errors.New("incomplete task model")
	}
	base := "/tmp"
	if runtime.GOOS == "windows" {
		base = os.TempDir()
	}
	if dir, err = privatefile.TempDir(base, "dsh-"); err != nil {
		return "", "", err
	}
	real, err := filepath.EvalSymlinks(dir)
	if err != nil {
		_ = os.Remove(dir)
		return "", "", err
	}
	dir = real
	if runtime.GOOS == "darwin" || runtime.GOOS == "windows" {
		if err := writePrivatePaths(dir, cfg.Home); err != nil {
			return dir, patch, err
		}
	}
	// Not in dir, which goes with this process.
	originals, err := json.Marshal(filepath.Join(cfg.Home, "originals"))
	if err != nil {
		return dir, patch, err
	}
	modules, err := plugin.ReadDir("plugin")
	if err != nil {
		return dir, patch, err
	}
	for _, module := range modules {
		data, err := plugin.ReadFile("plugin/" + module.Name())
		if err != nil {
			return dir, patch, err
		}
		if err := os.WriteFile(filepath.Join(dir, module.Name()), data, 0600); err != nil {
			return dir, patch, err
		}
	}
	patch = filepath.Join(dir, "patch.yml")
	// A Windows temp path can include YAML punctuation, spaces and backslashes.
	// Encode path scalars as JSON, which is also safe in a YAML flow mapping.
	scalar := func(s string) string {
		raw, _ := json.Marshal(s)
		return string(raw)
	}
	socket := filepath.Join(dir, "s")
	if runtime.GOOS == "windows" {
		socket = "\\\\.\\pipe\\voxt-dsh-" + rand.Text()
		auth, _ := json.Marshal(pipeAuth{Path: socket, Token: rand.Text()})
		if err := os.WriteFile(filepath.Join(dir, "pipe.json"), auth, 0600); err != nil {
			return dir, patch, err
		}
	}
	yml := "- insert:\n    - id: voxt-host\n      name: " + scalar(filepath.Join(dir, "index.mjs")) + "\n      config: {socket: " + scalar(socket) + ", home: " + string(originals) + "}\n"
	if command, desktop := desktopInvocation(cfg.Command); cfg.Computer && desktop {
		labels, err := json.Marshal(cfg.BrowserLabels)
		if err != nil {
			return dir, patch, err
		}
		cli, _ := json.Marshal(command)
		yml = strings.TrimSuffix(yml, "}\n") + ", computer: " + string(cli) + ", browserLabels: " + string(labels) + "}\n"
	}
	// Keep the user's global skill catalog out of task prompts. Project
	// skills still resolve from the task folder.
	yml += "- id: skill-filesystem\n  config: {agentsHome: " + scalar(dir) + "}\n"
	if cfg.BaseURL != "" {
		// The SDK profile already mounts llm-pi-ai. Add only this process's
		// route. JSON quoting keeps the address and model inert in YAML.
		route := map[string]any{
			"api": "openai-completions", "baseURL": cfg.BaseURL, "apiKeyEnv": CompatibleKeyEnv,
			"models": []map[string]string{{"id": cfg.Model}},
		}
		data, err := json.Marshal(map[string]any{"providers": map[string]any{compatibleProvider: route}})
		if err != nil {
			return dir, patch, err
		}
		yml += "- id: llm-pi-ai\n  config: " + string(data) + "\n"
	}
	return dir, patch, os.WriteFile(patch, []byte(yml), 0o600)
}

// needed is what stays of the environment when it is Bare.
var needed = []string{"PATH", "HOME", "LANG", "TMPDIR", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"}

// environ is the environment of dsh: its home, what it may do, and
// Homebrew's commands, which an app opened from the Finder does not have
// in its PATH.
func environ(cfg Config) []string {
	if runtime.GOOS == "windows" {
		return windowsEnvironment(cfg)
	}
	mode := "danger-full-access"
	if cfg.Approve {
		mode = "workspace-write"
	}
	env := os.Environ()
	if cfg.Bare {
		env = slices.DeleteFunc(env, func(kv string) bool {
			name, _, _ := strings.Cut(kv, "=")
			return !slices.Contains(needed, strings.ToUpper(name))
		})
	}
	if cfg.BaseURL != "" {
		env = slices.DeleteFunc(env, func(kv string) bool {
			return strings.HasPrefix(kv, "DEEPSEEK_API_KEY=") || strings.HasPrefix(kv, CompatibleKeyEnv+"=")
		})
	}
	env = append(env, cfg.Env...)
	path := "/usr/bin:/bin:/usr/sbin:/sbin"
	for _, kv := range env {
		if value, ok := strings.CutPrefix(kv, "PATH="); ok {
			path = value
		}
	}
	// The last one of a name counts.
	return append(env, "PATH="+path+":/opt/homebrew/bin:/usr/local/bin", "DSH_HOME="+cfg.Home, "DSH_PERMISSION_MODE="+mode)
}

// status is the plugin's answer.
type status struct {
	OK         bool     `json:"ok"`
	Cancelling bool     `json:"cancelling"`
	Was        string   `json:"was"` // "idle" when no turn ran
	Subagents  []string `json:"subagents"`
	Jobs       []string `json:"jobs"`
	Error      string   `json:"error"`
}

// plugin asks the plugin for method on the conversation id: "steer" puts
// text into the turn that runs, "cancel" ends the turn with its subagents
// and their commands, and answers once they ended, "status" tells what
// runs.
func (p *process) plugin(wait time.Duration, method, id, text string) (status, error) {
	return p.send(wait, map[string]string{"method": method, "sessionId": id, "text": text})
}

// send is plugin for a method with fields of its own.
func (p *process) send(wait time.Duration, message map[string]string) (status, error) {
	method := message["method"]
	var answer status
	start := time.Now()
	by := start.Add(wait)
	// A responsive runtime gets the full budget to drain jobs and save the session.
	if method == "cancel" {
		wait = min(wait, 1250*time.Millisecond)
	}
	c, err := p.connectPlugin(message, wait)
	if err != nil {
		return answer, err
	}
	defer c.Close()
	if err := c.SetDeadline(start.Add(wait)); err != nil {
		return answer, err
	}
	if err := json.NewEncoder(c).Encode(message); err != nil {
		return answer, err
	}
	decoder := json.NewDecoder(c)
	if err := decoder.Decode(&answer); err != nil {
		return status{}, err
	}
	if method != "cancel" || !answer.Cancelling {
		return answer, nil
	}
	if err := c.SetReadDeadline(by); err != nil {
		return status{}, err
	}
	var final status
	err = decoder.Decode(&final)
	return final, err
}

// stderr is the end of what it wrote there.
func (p *process) stderr() string {
	p.mu.Lock()
	defer p.mu.Unlock()
	return strings.Join(p.tail, "\n")
}

func (p *process) kill(sig syscall.Signal) {
	if p.job != nil {
		p.job.terminate()
		return
	}
	_ = signalGroup(p.cmd.Process.Pid, sig)
}

// stopRuntime is also used when a hung SDK has blocked the job queue.
func (p *process) stopRuntime() {
	if p.job != nil {
		p.job.terminate()
		return
	}
	_ = p.cmd.Process.Kill()
}

// close ends it. It saves the conversation when it is let to end by
// itself: killed right after an answer, it had lost that answer.
func (p *process) close() {
	ctx, cancel := context.WithTimeout(context.Background(), closeWait)
	_ = p.call(ctx, "shutdown", nil)
	cancel()
	_ = p.stdin.Close()
	for _, sig := range []syscall.Signal{syscall.SIGTERM, syscall.SIGKILL} {
		select {
		case <-p.exited:
		case <-time.After(closeWait):
			p.kill(sig)
		}
	}
	<-p.exited
	p.kill(syscall.SIGKILL)
	if p.existing != nil {
		_ = p.stopServices(nil, time.Now().Add(closeWait))
	}
}

// Before a hung runtime exits, remember its known workers while their
// parents are still present. close rechecks them with the normal service
// ownership rules. A marker alone must never select an application.
func (p *process) killAll() {
	if p.existing != nil {
		if all, err := p.children(); err == nil {
			p.observed.Store(&all)
		}
	}
	p.stopRuntime() // close waits for exit and cleans up the services.
}

// left reports whether the conversation still owns a service.
func (p *process) left() bool {
	all, err := p.children()
	return err != nil || len(all) != 0
}
