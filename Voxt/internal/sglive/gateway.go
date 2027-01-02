package sglive

import (
	"cmp"
	"context"
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"time"
)

// gatewayMode is how the gateway in the app works: the original SGLive on the
// desktop, with its own bar and microphone.
var gatewayMode = []string{"--supervised", "--desktop", "--native-client", "--executor-notes"}

const (
	// gatewayReadyWait bounds a start. The first one after an update reads
	// the whole Python runtime from the disk.
	gatewayReadyWait = time.Minute
	// permissionsWait bounds a run that only reads the permissions.
	permissionsWait = 30 * time.Second
)

// BarStyle sets the size, colours and font of the bar.
type BarStyle struct {
	Large  bool
	Theme  string // settings.ThemeLight, ThemeDark or ThemeBlack; "": the bar's own
	Accent string // #rrggbb; "": the default green
	Font   string // "serif", "system" or "mono"; "": the bar's own
}

// Gateway is SGLive in the app, a program that Voxt starts and stops.
type Gateway struct {
	Program     string
	LogDir      string // for SGLive's session logs; "": where it likes
	MaxSteps    int    // of one task; 0: the limit of the gateway
	Style       BarStyle
	Polish      bool          // it asks Ears for a request to be polished
	ReadyWait   time.Duration // 0: gatewayReadyWait
	Spare       *Run          // from Warm with the same settings and model; nil: Start starts a new process
	GazeProgram string
	Gaze        bool
	// ApproveAll: ordinary actions ask for no confirmation.
	ApproveAll bool
	// Started and Ended run before the gateway can act and after its process
	// is gone, Mic when the microphone goes on or off or did not, Typing when the user
	// starts or ends typing in the bar, and Log takes what Voxt's log says of it. Each
	// may be nil.
	Started, Ended func(pid int)
	Mic, Typing    func(active bool)
	Log            func(level, message string)
}

// Model is what a gateway works with.
type Model struct {
	BaseURL, Name, Key string
	Request            *RequestShape // nil: an SGLang server, or one like it
}

// RequestShape is how a model service wants its requests.
type RequestShape struct {
	MaxTokensField string         `json:"max_tokens_field"`
	ExtraBody      map[string]any `json:"extra_body"` // a JSON merge patch
}

// FindGateway finds the gateway in the app's resources, where
// scripts/build-sglive.sh and build-sglive-windows.sh put it.
func FindGateway(resources string) (Gateway, bool) {
	python := filepath.Join("bin", "python3.12")
	if runtime.GOOS == "windows" {
		python = "python.exe"
	}
	for _, dir := range []string{"sglive", filepath.Join(runtime.GOOS+"-"+runtime.GOARCH, "sglive")} {
		program := filepath.Join(resources, dir, python)
		if info, err := os.Stat(program); err == nil && info.Mode().IsRegular() {
			g := Gateway{Program: program}
			if runtime.GOOS == "darwin" {
				camera := filepath.Join(resources, dir, "bin", "sglive-gaze")
				if file, err := os.Stat(camera); err == nil && file.Mode().IsRegular() && file.Mode().Perm()&0111 != 0 {
					g.GazeProgram = camera
				}
			}
			return g, true
		}
	}
	return Gateway{}, false
}

// command has none of Voxt's environment but what a program needs to run and
// to reach the network: it can hold keys.
func (g Gateway) command(ctx context.Context, args ...string) *exec.Cmd {
	cmd := exec.CommandContext(ctx, g.Program, append([]string{"-I", "-B", "-m", "gateway"}, args...)...)
	needed := append([]string{"HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"}, systemVariables...)
	cmd.Env = slices.DeleteFunc(os.Environ(), func(variable string) bool {
		name, _, _ := strings.Cut(variable, "=")
		return !slices.Contains(needed, strings.ToUpper(name))
	})
	cmd.Env = append(cmd.Env, "PATH="+systemPath())
	cmd.SysProcAttr = noConsole
	cmd.WaitDelay = time.Second // a child of the gateway can hold its output open
	return cmd
}

// Permissions are those that macOS gives the gateway.
type Permissions struct{ Accessibility, ScreenRecording, InputMonitoring bool }

// Permissions has the gateway read its permissions, without asking for any. What
// it does not say is an error, not a no.
func (g Gateway) Permissions(ctx context.Context) (Permissions, error) {
	started := time.Now()
	if g.Log != nil {
		defer func() { g.Log("debug", fmt.Sprintf("SGLive permission probe: %s", time.Since(started))) }()
	}
	ctx, done := context.WithTimeout(ctx, permissionsWait)
	defer done()
	out, err := g.command(ctx, "--permissions").Output()
	if ctx.Err() != nil {
		err = ctx.Err()
	}
	if err != nil {
		return Permissions{}, fmt.Errorf("sglive: read the permissions: %w", err)
	}
	var got struct {
		Accessibility   *bool `json:"accessibility"`
		ScreenRecording *bool `json:"screen_recording"`
		InputMonitoring *bool `json:"input_monitoring"`
	}
	if err := json.Unmarshal(out, &got); err != nil {
		return Permissions{}, fmt.Errorf("sglive: read the permissions: %w", err)
	}
	if got.Accessibility == nil || got.ScreenRecording == nil || got.InputMonitoring == nil {
		return Permissions{}, errors.New("sglive: the gateway did not say which permissions it has")
	}
	return Permissions{*got.Accessibility, *got.ScreenRecording, *got.InputMonitoring}, nil
}

// arguments are the same for a process from Warm and for the start that uses it.
func (g Gateway) arguments(model Model) []string {
	args := append(slices.Clone(gatewayMode), "--executor-base-url", model.BaseURL, "--executor-model", model.Name)
	if g.LogDir != "" {
		args = append(args, "--session-log-dir", g.LogDir)
	}
	if g.MaxSteps != 0 {
		args = append(args, "--max-steps", strconv.Itoa(g.MaxSteps))
	}
	if g.ApproveAll {
		args = append(args, "--approve-all")
	}
	if g.Gaze {
		args = append(args, "--gaze")
	}
	if g.Polish {
		args = append(args, "--polish-requests")
	}
	if g.Style.Large {
		args = append(args, "--large-bar")
	}
	if g.Style.Theme != "" {
		args = append(args, "--bar-theme", g.Style.Theme)
	}
	if g.Style.Font != "" {
		args = append(args, "--bar-font", g.Style.Font)
	}
	if g.Style.Accent != "" {
		args = append(args, "--bar-color", g.Style.Accent)
	}
	return args
}

// Warm starts a process that only loads what SGLive needs, for a later Start to
// use as Spare. It gets no key, shows nothing and tells the callbacks nothing.
func (g Gateway) Warm(model Model) (*Run, error) { return g.spawn(model) }

// Start starts SGLive and returns once its bar can be used. asr is the address
// for what the microphone hears. After an error no process is left.
func (g Gateway) Start(ctx context.Context, model Model, asr string) (*Run, error) {
	started := time.Now()
	line := startLine{Token: rand.Text() + rand.Text(), Key: model.Key, Request: model.Request, ASRBaseURL: asr}
	r := g.Spare
	if r == nil || !r.begin(g, line) {
		var err error
		if r, err = g.spawn(model); err != nil {
			return nil, fmt.Errorf("sglive: start SGLive: %w", err)
		}
		r.begin(g, line)
	}
	if err := r.waitReady(ctx, cmp.Or(g.ReadyWait, gatewayReadyWait)); err != nil {
		r.Discard()
		return nil, err
	}
	if g.Log != nil {
		g.Log("debug", fmt.Sprintf("SGLive start to ready: %s", time.Since(started)))
	}
	return r, nil
}
