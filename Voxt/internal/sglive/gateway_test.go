package sglive

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive/sglivetest"
)

// crashEnv makes the test binary a Voxt that starts the gateway of that path and
// is killed while it runs.
const crashEnv = "SGLIVE_CRASHING_VOXT"

func TestMain(m *testing.M) {
	sglivetest.GatewayMain()
	if program := os.Getenv(crashEnv); program != "" {
		if _, err := (Gateway{Program: program}).Start(context.Background(), testModel, testASR); err != nil {
			panic(err)
		}
		self, _ := os.FindProcess(os.Getpid())
		_ = self.Kill()
		select {}
	}
	os.Exit(m.Run())
}

var testModel = Model{BaseURL: "https://models.example/v1", Name: "sees-well", Key: "sk-secret-key",
	Request: &RequestShape{MaxTokensField: "max_completion_tokens", ExtraBody: map[string]any{"temperature": nil}}}

const testASR = "http://127.0.0.1:1/secret-path/v1"

func startGateway(t *testing.T, g Gateway) *Run {
	t.Helper()
	r, err := g.Start(t.Context(), testModel, testASR)
	if err != nil {
		t.Fatal(err)
	}
	return r
}

func noneLeft(t *testing.T, fake *sglivetest.Gateway) {
	t.Helper()
	if left := fake.Left(t); len(left) > 0 {
		t.Errorf("processes %v are left", left)
	}
}

func next(t *testing.T, mic chan bool) bool {
	t.Helper()
	select {
	case on := <-mic:
		return on
	case <-time.After(10 * time.Second):
		t.Fatal("the gateway said nothing")
		return false
	}
}

// TestGatewayRuns: a bar opens, its microphone goes on and off by both sides, and
// Voxt closes it.
func TestGatewayRuns(t *testing.T) {
	fake := sglivetest.NewGateway(t, "")
	var hooks []string
	mic, typing := make(chan bool, 4), make(chan bool, 4)
	r := startGateway(t, Gateway{Program: fake.Program, Mic: func(on bool) { mic <- on }, Typing: func(on bool) { typing <- on },
		Started: func(int) { hooks = append(hooks, "started") }, Ended: func(int) { hooks = append(hooks, "ended") }})
	r.SetHold(true)
	r.SetHold(false)
	r.SetMic(true)
	if !next(t, mic) {
		t.Error("the microphone is off after mic: true")
	}
	fake.ClickMic(t, fake.Runs(t)[0])
	if next(t, mic) {
		t.Error("the microphone is on after a click")
	}
	for _, want := range []bool{true, false} {
		if fake.ClickField(t, fake.Runs(t)[0]); next(t, typing) != want {
			t.Errorf("typing in the bar is not %t", want)
		}
	}
	r.Stop()
	if err := r.Wait(); err != nil {
		t.Errorf("a stop is an error: %v", err)
	}
	r.SetMic(true) // late, and must do nothing
	noneLeft(t, fake)
	if want := []string{`{"hold":true}`, `{"hold":false}`, `{"mic":true}`}; !slices.Equal(fake.Said(t), want) {
		t.Errorf("said %q", fake.Said(t))
	}
	if !slices.Equal(hooks, []string{"started", "ended"}) {
		t.Errorf("hooks: %q", hooks)
	}
}

// TestGatewayLogsFailedRequests: while it runs, the log gets why a request failed,
// without a secret, and who turned the microphone on, and nothing else that the
// gateway writes.
func TestGatewayLogsFailedRequests(t *testing.T) {
	logged, mic := make(chan string, 8), make(chan string, 8)
	fake := sglivetest.NewGateway(t, sglivetest.ModeFails)
	r := startGateway(t, Gateway{Program: fake.Program, Log: func(level, message string) {
		switch level {
		case "warning":
			logged <- message
		case "debug":
			if strings.HasPrefix(message, micChange) {
				mic <- message
			}
		}
	}})
	select {
	case message := <-logged:
		if !strings.HasPrefix(message, failedRequest+"ConnectError") || strings.Contains(message, testModel.Key) || strings.Contains(message, "secret-path") {
			t.Errorf("logged %q", message)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("nothing in the log")
	}
	r.Stop()
	if len(logged) > 0 {
		t.Errorf("also logged %q", <-logged)
	}
	// It came before the failed request, on the same stream.
	if len(mic) != 1 || <-mic != micChange+"Voxt turns it on" {
		t.Error("the microphone line is not in the log once")
	}
}

// TestGatewayEnds: x is not a failure, and a crash is not x.
func TestGatewayEnds(t *testing.T) {
	fake := sglivetest.NewGateway(t, "")
	r := startGateway(t, Gateway{Program: fake.Program})
	fake.ClickX(t, fake.Runs(t)[0])
	if err := r.Wait(); !errors.Is(err, ErrClosed) {
		t.Errorf("x: %v", err)
	}
	r.Stop() // of one that is gone
	if err := r.Wait(); !errors.Is(err, ErrClosed) {
		t.Errorf("x, then a stop: %v", err)
	}
	r = startGateway(t, Gateway{Program: fake.Program})
	fake.Crash(t, fake.Runs(t)[1])
	how := "killed"
	if runtime.GOOS == "windows" {
		how = "exit status 1"
	}
	if err := r.Wait(); !errors.Is(err, ErrEnded) || !strings.Contains(err.Error(), how) {
		t.Errorf("a crash: %v", err)
	}
}

// TestGatewayGetsSecretsOnlyOnItsInput: other programs can read the arguments and
// the environment of a process.
func TestGatewayGetsSecretsOnlyOnItsInput(t *testing.T) {
	t.Setenv("OPENAI_API_KEY", "sk-from-the-shell")
	fake := sglivetest.NewGateway(t, "")
	for range 2 {
		startGateway(t, Gateway{Program: fake.Program, LogDir: "/tmp/logs"}).Stop()
	}
	var tokens []string
	for _, run := range fake.Runs(t) {
		var line map[string]any
		if err := json.Unmarshal([]byte(run.Input), &line); err != nil {
			t.Fatal(err)
		}
		token, _ := line["token"].(string)
		tokens = append(tokens, token)
		delete(line, "token")
		if want := map[string]any{"key": testModel.Key, "asr_base_url": testASR, "request": map[string]any{
			"max_tokens_field": "max_completion_tokens", "extra_body": map[string]any{"temperature": nil}}}; len(token) < 32 || !reflect.DeepEqual(line, want) {
			t.Errorf("input %s", run.Input)
		}
		seen := strings.Join(append(run.Args, run.Env...), "\n")
		for _, secret := range []string{testModel.Key, token, "secret-path", "sk-from-the-shell"} {
			if strings.Contains(seen, secret) {
				t.Errorf("%s in %s", secret, seen)
			}
		}
		want := []string{"-I", "-B", "-m", "gateway", "--supervised", "--desktop", "--native-client", "--executor-notes",
			"--executor-base-url", testModel.BaseURL, "--executor-model", testModel.Name, "--session-log-dir", "/tmp/logs"}
		if !slices.Equal(run.Args[1:], want) {
			t.Errorf("arguments %q", run.Args)
		}
	}
	if len(tokens) != 2 || tokens[0] == tokens[1] {
		t.Error("two runs have one token")
	}
}

// TestGatewayDoesNotStart: the error says why, without a secret, and no process is left.
func TestGatewayDoesNotStart(t *testing.T) {
	for mode, want := range map[string]error{sglivetest.ModeExits: ErrEnded, sglivetest.ModeSilent: ErrNotReady} {
		t.Run(mode, func(t *testing.T) {
			fake := sglivetest.NewGateway(t, mode)
			var logs []string
			_, err := Gateway{Program: fake.Program, ReadyWait: 3 * time.Second, Log: func(_, m string) { logs = append(logs, m) }}.Start(t.Context(), testModel, testASR)
			if !errors.Is(err, want) {
				t.Fatalf("got %v, want %v", err, want)
			}
			if mode == sglivetest.ModeExits && !strings.Contains(err.Error(), "exit status 2") {
				t.Errorf("%v does not say how it ended", err)
			}
			said := err.Error() + strings.Join(logs, "\n")
			if strings.Contains(said, testModel.Key) || strings.Contains(said, "secret-path") || len(logs) != 2 {
				t.Errorf("error and logs: %s", said)
			}
			noneLeft(t, fake)
		})
	}
	if _, err := (Gateway{Program: "/no/such/program"}).Start(t.Context(), testModel, testASR); err == nil {
		t.Error("a missing program started")
	}
}

func TestGatewayStartIsCancelled(t *testing.T) {
	fake := sglivetest.NewGateway(t, sglivetest.ModeSilent)
	ctx, cancel := context.WithCancel(t.Context())
	_, err := Gateway{Program: fake.Program, Started: func(int) { cancel() }}.Start(ctx, testModel, testASR)
	if !errors.Is(err, context.Canceled) {
		t.Errorf("got %v", err)
	}
	noneLeft(t, fake)
}

// TestGatewayIsKilled: one that ignores the end of its input and SIGTERM.
func TestGatewayIsKilled(t *testing.T) {
	t.Parallel()
	fake := sglivetest.NewGateway(t, sglivetest.ModeStuck)
	startGateway(t, Gateway{Program: fake.Program}).Stop()
	noneLeft(t, fake)
}

// TestGatewayEndsWithVoxt: a Voxt that is killed cannot stop anything itself.
func TestGatewayEndsWithVoxt(t *testing.T) {
	fake := sglivetest.NewGateway(t, "")
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	voxt := exec.Command(self)
	voxt.Env = append(os.Environ(), crashEnv+"="+fake.Program)
	if err := voxt.Run(); err == nil || len(fake.Runs(t)) != 1 {
		t.Fatalf("Voxt was not killed with a gateway: %v, %d runs", err, len(fake.Runs(t)))
	}
	for deadline := time.After(10 * time.Second); len(fake.Left(t)) > 0; {
		select {
		case <-deadline:
			t.Fatalf("processes %v are left", fake.Left(t))
		case <-time.After(10 * time.Millisecond):
		}
	}
}

// TestGatewayStartsWithASpare: the start uses the process that waits, which got no
// key before and told nobody of itself, and a new one if that process is gone.
func TestGatewayStartsWithASpare(t *testing.T) {
	fake := sglivetest.NewGateway(t, "")
	var hooks []int
	g := Gateway{Program: fake.Program, MaxSteps: 7, Started: func(pid int) { hooks = append(hooks, pid) }, Ended: func(pid int) { hooks = append(hooks, -pid) }}
	for _, gone := range []bool{false, true} {
		hooks = nil
		spare, err := g.Warm(testModel)
		if err != nil {
			t.Fatal(err)
		}
		if gone {
			spare.Discard()
		}
		if len(hooks) > 0 {
			t.Errorf("hooks of a spare process: %v", hooks)
		}
		g.Spare = spare
		g.Vocode = func(VocodeRequest) {}
		r := startGateway(t, g)
		pid := r.cmd.Process.Pid
		if used := pid == spare.cmd.Process.Pid; used == gone {
			t.Errorf("gone %t, used %t", gone, used)
		}
		runs := fake.Runs(t)
		if !strings.Contains(runs[len(runs)-1].Input, `"vocode":true`) {
			t.Errorf("gone %t, Vocode was not enabled on start", gone)
		}
		if run := runs[len(runs)-1]; run.PID != pid || !strings.Contains(run.Input, testModel.Key) || strings.Contains(strings.Join(run.Args, " "), testModel.Key) || !slices.Contains(run.Args, "7") {
			t.Errorf("run %+v, want process %d", run, pid)
		}
		r.Stop()
		if !slices.Equal(hooks, []int{pid, -pid}) {
			t.Errorf("hooks %v for process %d", hooks, pid)
		}
	}
	noneLeft(t, fake)
}

func TestGatewayPermissions(t *testing.T) {
	fake := sglivetest.NewGateway(t, "")
	g := Gateway{Program: fake.Program}
	fake.Allow(t, `{"accessibility": true, "screen_recording": false, "input_monitoring": true}`)
	if got, err := g.Permissions(t.Context()); err != nil || got != (Permissions{Accessibility: true, InputMonitoring: true}) {
		t.Errorf("got %+v, %v", got, err)
	}
	for _, printed := range []string{"", "Traceback", `{"accessibility": true, "screen_recording": true}`} {
		fake.Allow(t, printed)
		if got, err := g.Permissions(t.Context()); err == nil {
			t.Errorf("%q gave %+v", printed, got)
		}
	}
}

func TestFindGateway(t *testing.T) {
	resources := t.TempDir()
	if g, ok := FindGateway(resources); ok {
		t.Errorf("found %s", g.Program)
	}
	program := filepath.Join(resources, "sglive", "bin", "python3.12")
	if runtime.GOOS == "windows" {
		program = filepath.Join(resources, "sglive", "python.exe")
	}
	if err := os.MkdirAll(filepath.Dir(program), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(program, nil, 0o755); err != nil {
		t.Fatal(err)
	}
	if g, ok := FindGateway(resources); !ok || g.Program != program {
		t.Errorf("found %q", g.Program)
	}
}

// TestTailHasNoHalfKey: a cut line can begin inside the key.
func TestTailHasNoHalfKey(t *testing.T) {
	var w tail
	_, _ = w.Write([]byte("wrong key " + testModel.Key + "\n" + strings.Repeat("x", mostOutput-6)))
	if got := w.String(); strings.Contains(got, "key") {
		t.Errorf("kept %.40q", got)
	}
}

// TestLines: events can come in pieces, and one that is too long does not spoil the next.
func TestLines(t *testing.T) {
	var got []string
	w := lines{each: func(line []byte) { got = append(got, string(line)) }}
	for _, part := range []string{"a", "b\nc\n", strings.Repeat("x", mostOutput), "y\nd", "\n"} {
		_, _ = w.Write([]byte(part))
	}
	if !slices.Equal(got, []string{"ab", "c", "d"}) {
		t.Errorf("got %q", got)
	}
}
