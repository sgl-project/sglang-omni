package sglivetest

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/signal"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"syscall"
	"testing"
	"time"
)

// Modes of a fake gateway. Without one it shows its bar and does as it is told.
const (
	ModeExits  = "exits"  // it fails before it is ready, and writes its input on stderr
	ModeSilent = "silent" // it is never ready
	ModeStuck  = "stuck"  // only a kill ends it
	ModeDeaf   = "deaf"   // its microphone does not open
	ModeFails  = "fails"  // its first request fails, and it writes its input on stderr with that
)

// Gateway is a program that behaves as the gateway in the app: the test binary
// itself, whose TestMain calls GatewayMain. It gets almost nothing of the
// environment, so a link to it in a directory of its own says what to do.
type Gateway struct {
	Program string
	dir     string
}

// Run is one run of a fake gateway.
type Run struct {
	PID   int
	Args  []string
	Env   []string
	Input string // its first line
}

// NewGateway makes a fake gateway, whose runs end with the test.
func NewGateway(t *testing.T, mode string) *Gateway {
	t.Helper()
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	g := &Gateway{dir: t.TempDir()}
	g.Program = filepath.Join(g.dir, "python3.12")
	if runtime.GOOS == "windows" {
		g.Program += ".exe"
	}
	if err := os.Link(self, g.Program); err != nil {
		t.Fatal(err)
	}
	g.SetMode(t, mode)
	g.Allow(t, `{"accessibility": true, "screen_recording": true, "input_monitoring": true}`)
	t.Cleanup(func() {
		for _, run := range g.Runs(t) {
			_ = kill(run.PID)
		}
	})
	return g
}

func kill(pid int) error {
	process, err := os.FindProcess(pid)
	if err != nil {
		return err
	}
	return process.Kill()
}

// SetMode is for the runs from now on.
func (g *Gateway) SetMode(t *testing.T, mode string) { g.write(t, "mode", mode) }

// Allow sets what --permissions prints.
func (g *Gateway) Allow(t *testing.T, printed string) { g.write(t, "permissions", printed) }

// Probes counts permission-only gateway invocations.
func (g *Gateway) Probes(t *testing.T) int {
	t.Helper()
	data, err := os.ReadFile(filepath.Join(g.dir, "probes"))
	if os.IsNotExist(err) {
		return 0
	} else if err != nil {
		t.Fatal(err)
	}
	return len(data)
}

func (g *Gateway) write(t *testing.T, name, text string) {
	t.Helper()
	// Probes read these files while the test changes the answer. Rename a
	// complete temporary file so a probe never reads a truncated JSON answer.
	path := filepath.Join(g.dir, name)
	temporary := path + ".tmp"
	if err := os.WriteFile(temporary, []byte(text), 0o600); err != nil {
		t.Fatal(err)
	}
	// Windows refuses replacement while a probe has the previous file
	// open without FILE_SHARE_DELETE. Never remove the old file first.
	until := time.Now().Add(3 * time.Second)
	for {
		err := os.Rename(temporary, path)
		if err == nil {
			return
		}
		if runtime.GOOS != "windows" || !time.Now().Before(until) || (!os.IsPermission(err) && !errors.Is(err, syscall.Errno(32))) {
			t.Fatal(err)
		}
		time.Sleep(2 * time.Millisecond)
	}
}

// Said are the lines after the first one that the runs got so far, in order.
func (g *Gateway) Said(t *testing.T) []string {
	t.Helper()
	data, err := os.ReadFile(filepath.Join(g.dir, "said"))
	if err != nil && !os.IsNotExist(err) {
		t.Fatal(err)
	}
	return strings.FieldsFunc(string(data), func(r rune) bool { return r == '\n' })
}

// ClickX is the user who closes the bar of the run.
func (g *Gateway) ClickX(t *testing.T, run Run) { g.click(t, run, "x") }

// ClickMic is a click on the bar's icon.
func (g *Gateway) ClickMic(t *testing.T, run Run) { g.click(t, run, "mic") }

// ClickField is a click on the bar's text field, and the next one ends the typing.
func (g *Gateway) ClickField(t *testing.T, run Run) { g.click(t, run, "field") }

// Crash ends the run without a chance to clean up.
func (g *Gateway) Crash(t *testing.T, run Run) {
	t.Helper()
	if err := kill(run.PID); err != nil {
		t.Fatal(err)
	}
}

func clicksOf(pid int) string { return fmt.Sprintf("clicks-%d", pid) }

func (g *Gateway) click(t *testing.T, run Run, on string) {
	t.Helper()
	if err := appendLine(filepath.Join(g.dir, clicksOf(run.PID)), on); err != nil {
		t.Fatal(err)
	}
}

func appendLine(path, line string) error {
	file, err := os.OpenFile(path, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o600)
	if err != nil {
		return err
	}
	defer file.Close()
	_, err = file.WriteString(line + "\n")
	return err
}

// Runs are the runs so far that got their input, in order.
func (g *Gateway) Runs(t *testing.T) []Run {
	t.Helper()
	data, err := os.ReadFile(filepath.Join(g.dir, "runs"))
	if err != nil && !os.IsNotExist(err) {
		t.Fatal(err)
	}
	var runs []Run
	for line := range strings.Lines(string(data)) {
		var run Run
		if err := json.Unmarshal([]byte(line), &run); err != nil {
			t.Fatal(err)
		}
		runs = append(runs, run)
	}
	return runs
}

// Left are the processes that still run.
func (g *Gateway) Left(t *testing.T) []int {
	t.Helper()
	var left []int
	for _, run := range g.Runs(t) {
		if alive(run.PID) {
			left = append(left, run.PID)
		}
	}
	return left
}

// GatewayMain is the fake gateway, and returns at once in any other process.
func GatewayMain() {
	self, err := os.Executable()
	if err != nil {
		panic(err)
	}
	if strings.HasPrefix(filepath.Base(self), "python3.12") {
		os.Exit(gateway(filepath.Dir(self)))
	}
}

// Windows can briefly deny an open during rename even when both names
// refer to complete files. Never accept an absent or short payload.
func readProbeFile(path string) ([]byte, error) {
	until := time.Now().Add(3 * time.Second)
	for {
		data, err := os.ReadFile(path)
		if err == nil || runtime.GOOS != "windows" || !time.Now().Before(until) || (!os.IsPermission(err) && !errors.Is(err, syscall.Errno(32))) {
			return data, err
		}
		time.Sleep(2 * time.Millisecond)
	}
}

func gateway(dir string) int {
	read := func(name string) string {
		data, _ := readProbeFile(filepath.Join(dir, name)) // a missing file is empty
		return string(data)
	}
	if slices.Contains(os.Args, "--permissions") {
		probes, err := os.OpenFile(filepath.Join(dir, "probes"), os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
		if err != nil {
			return 1
		}
		_, err = probes.WriteString("p")
		_ = probes.Close()
		if err != nil {
			return 1
		}
		fmt.Println(read("permissions"))
		return 0
	}
	mode := read("mode")
	input := bufio.NewReader(os.Stdin)
	line, _ := input.ReadString('\n')
	record, err := json.Marshal(Run{PID: os.Getpid(), Args: os.Args, Env: os.Environ(), Input: strings.TrimSpace(line)})
	if err != nil {
		panic(err)
	}
	note := func(name, line string) {
		if err := appendLine(filepath.Join(dir, name), line); err != nil {
			panic(err)
		}
	}
	clicks := make(chan string)
	go func() {
		for done := 0; ; time.Sleep(5 * time.Millisecond) {
			for _, click := range strings.Fields(read(clicksOf(os.Getpid())))[done:] {
				clicks <- click
				done++
			}
		}
	}()
	note("runs", string(record))

	if mode == ModeExits {
		fmt.Fprintln(os.Stderr, "bad input:", line)
		return 2
	}
	if mode == ModeStuck {
		signal.Ignore(syscall.SIGTERM)
	}
	lines := make(chan string)
	go func() {
		defer close(lines)
		for {
			line, err := input.ReadString('\n')
			if err != nil {
				return
			}
			lines <- strings.TrimSpace(line)
		}
	}()
	if mode != ModeSilent {
		fmt.Println(`{"event": "ready", "port": 49888}`)
	}
	if mode == ModeFails {
		fmt.Fprintf(os.Stderr, "the user said something\nSGLive microphone: Voxt turns it on\nSGLive could not do a request: ConnectError: %s", line)
	}
	mic, held, typing := false, false, false
	set := func(on bool) {
		mic = on && mode != ModeDeaf && (mic || !held)
		fmt.Printf("{\"event\": \"mic\", \"active\": %t}\n", mic)
	}
	for {
		select {
		case click := <-clicks:
			if click == "x" {
				return 0
			} else if click == "field" {
				typing = !typing
				fmt.Printf("{\"event\": \"typing\", \"active\": %t}\n", typing)
				continue
			}
			set(!mic)
		case line, open := <-lines:
			if !open && mode == ModeStuck {
				select {}
			} else if !open {
				return 0
			}
			note("said", line)
			var command struct {
				Mic, Hold *bool
				StopOrMic *bool `json:"stop_or_mic"` // a task always runs, so the microphone stays as it is
			}
			if err := json.Unmarshal([]byte(line), &command); err != nil {
				panic(err)
			}
			if command.Mic != nil {
				set(*command.Mic)
			} else if command.Hold != nil {
				held = *command.Hold
			} else if command.StopOrMic != nil {
				set(mic)
			}
		}
	}
}
