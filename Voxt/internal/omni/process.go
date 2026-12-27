package omni

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

// endpoint is a ready server's address and name.
type endpoint struct {
	host  string
	port  int
	model string // the model name requests carry
	pid   int
}

func (e endpoint) base() string { return fmt.Sprintf("http://%s:%d", e.host, e.port) }

// process is one server process.
type process struct {
	cmd    *exec.Cmd
	stdin  io.WriteCloser
	ep     endpoint
	exited chan struct{} // closed when it exited (exitErr set)
	// exitErr is the process's end (cmd.Wait), set before exited closes.
	exitErr error
	tail    *tail
	halting atomic.Bool // stop or kill asked for it: its exit is expected
	once    sync.Once
}

// readyEvent is the server's first line on stdout.
type readyEvent struct {
	Event  string `json:"event"`
	Host   string `json:"host"`
	Port   int    `json:"port"`
	Model  string `json:"model_name"`
	PID    int    `json:"server_pid"`
	Reason string `json:"reason"`
}

// spawn starts the server for spec's model in dir, verifying the
// speculative draft in draft ("" none); the channel gets its first event
// (or closes when stdout ends without one).
// cacheLimit: pass spec's --cache-limit-mb (the binary knows it).
func spawn(cfg Config, spec Spec, dir, draft string, cacheLimit bool) (*process, <-chan readyEvent, error) {
	if fi, err := os.Stat(dir); err != nil || !fi.IsDir() {
		return nil, nil, fmt.Errorf("no model directory %s", dir)
	}
	args := []string{"--supervised", "--host", "127.0.0.1", "--port", "0",
		"--model-directory", shortPath(dir), "--startup-timeout-s", ftoa(cfg.StartTimeout.Seconds())}
	bin, libraries := cfg.Binary, ""
	if b := exportedServer(cfg.Binary, spec, dir); b != "" {
		bin, draft = b, "" // the programs include their draft
		if exported(dir) {
			libraries = libraryFolder()
		}
	} else if exported(dir) {
		return nil, nil, fmt.Errorf("the speech runtime has no server for %s's exported programs", spec.ID)
	} else if spec.Binary != "" {
		// A runtime without Silero's copy (built before it, or sglang's
		// own build) runs it on qwen3_asr_server; the other kinds need
		// their own server.
		switch b := serverPath(filepath.Dir(cfg.Binary), spec.Binary); {
		case exists(b):
			bin = b
		case !servedByQwen(spec.Kind):
			return nil, nil, fmt.Errorf("the speech runtime has no %s (it was built without this model's server)", spec.Binary)
		}
	}
	args = append(args, spec.launchArgs(cacheLimit)...)
	if draft != "" {
		args = append(args, "--draft-model-path", shortPath(draft))
		if spec.Kind == kindQwen3ASR || spec.Kind == kindMoss {
			// Qwen3-ASR's 8-bit drafts matched bf16 on the eval set (#3874);
			// MOSS's gives the same text on it and on long recordings.
			args = append(args, "--draft-bits", "8")
		}
	}
	cmd := exec.Command(shortPath(bin), args...)
	cmd.Env = append(serverEnv(os.Environ(), cfg.Binary), kindEnv(spec.Kind)...)
	if filepath.Dir(bin) == filepath.Dir(cfg.Binary) {
		cmd.Env = append(cmd.Env, cudaEnv(cfg.CUDA)...)
	}
	if libraries != "" {
		cmd.Env = append(cmd.Env, "TMP="+shortPath(libraries))
	}
	cmd.Env = append(cmd.Env, cfg.Env...)
	noWindow(cmd)
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return nil, nil, err
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return nil, nil, err
	}
	stderr, err := cmd.StderrPipe()
	if err != nil {
		return nil, nil, err
	}
	if err := cmd.Start(); err != nil {
		return nil, nil, err
	}
	p := &process{cmd: cmd, stdin: stdin, exited: make(chan struct{}), tail: &tail{limit: 2048}}
	ready := make(chan readyEvent, 1)
	var pipes sync.WaitGroup
	pipes.Go(func() {
		sc := bufio.NewScanner(stdout)
		sc.Buffer(make([]byte, 64<<10), 1<<20)
		first := true
		for sc.Scan() {
			var ev readyEvent
			if json.Unmarshal(sc.Bytes(), &ev) != nil || ev.Event == "" {
				continue
			}
			if first {
				first = false
				ready <- ev
			}
		}
		close(ready)
	})
	pipes.Go(func() {
		sc := bufio.NewScanner(stderr)
		for sc.Scan() {
			line := strings.TrimSpace(sc.Text())
			if line == "" {
				continue
			}
			p.tail.add(line)
			cfg.Log("warning", "omni "+spec.ID+": "+line)
		}
	})
	go func() {
		pipes.Wait() // Wait closes the pipes: read them to the end first
		p.exitErr = cmd.Wait()
		if libraries != "" {
			_ = os.RemoveAll(libraries)
		}
		close(p.exited)
	}()
	return p, ready, nil
}

// waitReady waits for the ready event; a server that sends none within
// timeout is killed (a stalled load).
func (p *process) waitReady(ready <-chan readyEvent, timeout time.Duration) error {
	timer := time.NewTimer(timeout)
	defer timer.Stop()
	select {
	case ev, ok := <-ready:
		switch {
		case !ok:
			<-p.exited
			return fmt.Errorf("it exited before it was ready (%v): %s", p.exitErr, p.tail.String())
		case ev.Event == "ready" && ev.Port > 0:
			p.ep = endpoint{host: ev.Host, port: ev.Port, model: ev.Model, pid: ev.PID}
			if p.ep.host == "" {
				p.ep.host = "127.0.0.1"
			}
			return nil
		case ev.Event == "failed":
			p.kill()
			if strings.Contains(ev.Reason, noGPUReason) {
				return fmt.Errorf("%w: %s", asr.ErrNoGPU, ev.Reason)
			}
			return errors.New(ev.Reason)
		default:
			p.kill()
			return fmt.Errorf("unexpected first event %q", ev.Event)
		}
	case <-timer.C:
		p.kill()
		return fmt.Errorf("not ready within %v", timeout)
	}
}

// pidOf is its process id.
func (p *process) pidOf() int {
	if p.cmd.Process == nil {
		return 0
	}
	return p.cmd.Process.Pid
}

func (p *process) alive() bool {
	select {
	case <-p.exited:
		return false
	default:
		return true
	}
}

// stopping reports whether its end was asked for.
func (p *process) stopping() bool { return p.halting.Load() }

// stop asks for an orderly shutdown ({"command":"shutdown"} and the end
// of stdin), then escalates to SIGTERM and SIGKILL; it returns once the
// process exited.
func (p *process) stop() {
	p.halting.Store(true)
	p.once.Do(func() {
		_, _ = io.WriteString(p.stdin, "{\"command\": \"shutdown\"}\n")
		_ = p.stdin.Close()
	})
	if p.wait(shutdownGrace) {
		return
	}
	_ = p.cmd.Process.Signal(terminateSignal)
	if p.wait(terminateGrace) {
		return
	}
	p.kill()
	<-p.exited
}

// kill ends it at once.
func (p *process) kill() {
	p.halting.Store(true)
	_ = p.cmd.Process.Kill()
}

func (p *process) wait(d time.Duration) bool {
	select {
	case <-p.exited:
		return true
	case <-time.After(d):
		return false
	}
}

// noGPUReason starts a server's load failure on a computer without a GPU
// it runs on (qwen3_asr_server.cpp's RequireGpu, on Windows).
const noGPUReason = "no usable NVIDIA GPU"

// serverEnv is VoxtNew's environment without the dynamic loader's
// settings a debugger or test runner injects (Voxt's runtimeEnvironment),
// with what binary's platform adds (platformEnv).
func serverEnv(env []string, binary string) []string {
	out := make([]string, 0, len(env))
	for _, kv := range env {
		if strings.HasPrefix(kv, "DYLD_") || strings.HasPrefix(kv, "__XPC_DYLD_") {
			continue
		}
		out = append(out, kv)
	}
	return append(out, platformEnv(env, binary)...)
}

// knowsCacheLimit runs cfg.Binary with an invalid --cache-limit-mb: a
// server that knows the flag refuses its value ("--cache-limit-mb must
// …"), an older one the flag itself ("unknown argument"), both before
// loading anything. Anything else (no answer in 10 s, a binary that does
// not run) counts as not knowing it: the launch says what is wrong.
func knowsCacheLimit(cfg Config) bool {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, shortPath(cfg.Binary), "--model-kind", kindQwen3ASR,
		"--model-directory", os.DevNull, "--cache-limit-mb", "-2")
	cmd.Env = append(append(serverEnv(os.Environ(), cfg.Binary), cudaEnv(cfg.CUDA)...), cfg.Env...)
	noWindow(cmd)
	out, _ := cmd.CombinedOutput()
	return strings.Contains(string(out), "--cache-limit-mb must")
}

// tail keeps the last lines a process wrote on stderr, to say why it
// failed.
type tail struct {
	mu    sync.Mutex
	limit int
	lines []string
	size  int
}

func (t *tail) add(line string) {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.lines = append(t.lines, line)
	t.size += len(line) + 1
	for t.size > t.limit && len(t.lines) > 1 {
		t.size -= len(t.lines[0]) + 1
		t.lines = t.lines[1:]
	}
}

func (t *tail) String() string {
	t.mu.Lock()
	defer t.mu.Unlock()
	if len(t.lines) == 0 {
		return "(no output)"
	}
	return strings.Join(t.lines, " | ")
}

// exported reports whether dir holds a model exported for ExecuTorch
// (examples/executorch_asr/export.py), which only the servers of
// sglang_omni_mlx/native/executorch run.
func exported(dir string) bool {
	return exists(filepath.Join(dir, "decoder.ptd")) || exists(filepath.Join(dir, "model.ptd"))
}

// exportedServer is the ExecuTorch server for spec's model in dir, from the
// executorch folder beside binary's: the exported models', and Silero's, which
// there runs on the CPU and takes no GPU memory. "" for none.
func exportedServer(binary string, spec Spec, dir string) string {
	if !exported(dir) && spec.Kind != kindSileroVAD {
		return ""
	}
	name := spec.Binary
	if name == "" {
		name = filepath.Base(ServerBinary)
	}
	server := serverPath(filepath.Join(filepath.Dir(filepath.Dir(binary)), "executorch"), name)
	if !exists(server) {
		return ""
	}
	return server
}

// serverPath is server name's binary in dir, with the .exe Windows gives it.
func serverPath(dir, name string) string {
	p := filepath.Join(dir, name)
	if runtime.GOOS == "windows" && !exists(p) {
		p += ".exe"
	}
	return p
}

// exists reports whether path is a file that can be found.
func exists(path string) bool {
	_, err := os.Stat(path)
	return err == nil
}
