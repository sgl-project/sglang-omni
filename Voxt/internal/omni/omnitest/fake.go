// Package omnitest is a fake qwen3_asr_server for tests: a test binary
// runs it instead of its tests when OMNI_FAKE is set, so internal/omni's
// Runtime spawns a real process and talks to it over real pipes, HTTP and
// WebSockets, without a Mac or a model. In the test package:
//
//	func TestMain(m *testing.M) {
//		if omnitest.Enabled() {
//			omnitest.Main()
//		}
//		os.Exit(m.Run())
//	}
//
// and point omni.Config's Binary at os.Executable() with Env:
// omnitest.Env(opts). It speaks the launch protocol (the ready line, the
// shutdown command, the end of stdin) and serves /health,
// /v1/audio/transcriptions (SSE, with heartbeats), /v1/realtime (a
// partial per second of audio, the final segment on commit),
// /v1/vad/speech_timestamps and /v1/vad/stream (speech is audio louder
// than -34 dBFS). Every launch and request is appended to Opts.Log as a
// JSON line (Record), for the tests to check what was sent.
package omnitest

import (
	"encoding/json"
	"fmt"
	"net/url"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"
)

// EnvFake holds a fake's options (Env).
const EnvFake = "OMNI_FAKE"

// Modes of a fake.
const (
	ModeNormal = ""
	// ModeFail reports {"event":"failed"} instead of ready.
	ModeFail = "fail"
	// ModeNoGPU fails as a server on a computer without a GPU it runs on.
	ModeNoGPU = "no-gpu"
	// ModeHang never reports, never stops on stdin (only a kill ends it).
	ModeHang = "hang"
	// ModeStall answers a Final's headers, then nothing (no heartbeat).
	ModeStall = "stall"
	// ModeCrashFinal exits during a Final.
	ModeCrashFinal = "crash-final"
	// ModeError answers a Final with an error event.
	ModeError = "error"
	// ModeVADError fails the voice activity endpoints.
	ModeVADError = "vad-error"
	// ModeDeaf reports ready, then never reads its stdin: neither the
	// shutdown command nor the end of stdin stops it (a server hung in
	// its exit); only a kill ends it.
	ModeDeaf = "deaf"
)

// Opts are a fake's options.
type Opts struct {
	Mode string
	// Log is a file the fake appends its records to (JSON lines).
	Log string
	// Text is a Final's text (default "fake transcript"); "{n}" in it is
	// the request's number (1 for the server's first Final).
	Text string
	// NoPromptText, when non-empty, answers a Final that has no prompt,
	// so a hotword test can make the no-context comparison differ.
	NoPromptText string
	// Answers are the texts of the first Finals, in turn, in place of the
	// others.
	Answers []string
	// SentPrompt, when non-empty, is the one prompt that Text and Echo answer:
	// a Final with another prompt hears the audio as one without does.
	SentPrompt string
	// WindowTexts adds Whisper's per-window metadata to a Final.
	WindowTexts []string
	// FailFrom: the Finals from this one on (1 = the first) answer an
	// error event, as ModeError does; 0: none.
	FailFrom int
	// note (chenye): FailAt fails one Final so the next Final can exercise fallback.
	FailAt int
	// Delay is how long a Final takes (default 50 ms).
	Delay time.Duration
	// Load is how long the model "loads" before ready.
	Load time.Duration
	// Echo: a Final with a prompt ends with the prompt's lines, as
	// Qwen3-ASR echoes its context on silence ("text。A，B。").
	Echo bool
	// RecordAudio keeps each Final request's PCM (base64) in its Record,
	// for tests that check what audio was recognised.
	RecordAudio bool
	// Older is a server from before --cache-limit-mb and
	// --keep-weights-resident: it refuses the flags as unknown arguments
	// (a newer one only refuses their invalid values).
	Older bool
	// LiveDrop: the realtime socket closes at transcription.done without
	// its answer, as a server that crashed.
	LiveDrop bool
	// LiveSegDelay slows the realtime partials after the first: the
	// server's recognition of the later audio lags behind the socket.
	LiveSegDelay time.Duration
	// LiveStall: the realtime socket answers the session update, then
	// never reads again (a hung server). Accepted sockets get a small
	// receive buffer, so the client's writer blocks on the socket.
	LiveStall bool
	// NoGPUBinaries names server executables (basename without .exe) that fail
	// with ModeNoGPU even when Mode is ModeNormal.
	NoGPUBinaries []string
	// NoDraft is a server from before --draft-model-path: it refuses the
	// flag as an unknown argument.
	NoDraft bool
	// Segments adds two speaker segments to every Final answer.
	Segments bool
	// SegmentTags puts MOSS timestamp and speaker tags in those segments.
	SegmentTags bool
	// TokenLimit ends the Final at the generation budget.
	TokenLimit bool
	// LiveMarkup sends MOSS's diarization markup in the live segments and
	// the completed text, as the real model sometimes does on its
	// plain-text instruction.
	LiveMarkup bool
	// note (chenye): GateURL holds fake requests until a test releases them.
	GateURL string
	// ExitDelay, in ModeCrashFinal, errors the Final to the client and
	// then waits this long before the process exits, so the in-use
	// crash's idle-before-unloaded event order happens every run.
	ExitDelay time.Duration
}

// Env is the environment that makes a test binary a fake with o.
func Env(o Opts) []string {
	v := url.Values{}
	v.Set("mode", o.Mode)
	v.Set("log", o.Log)
	v.Set("text", o.Text)
	v.Set("noprompttext", o.NoPromptText)
	v["windows"] = o.WindowTexts
	v["answers"] = o.Answers
	v.Set("sentprompt", o.SentPrompt)
	v["nogpubins"] = o.NoGPUBinaries
	v.Set("delay", o.Delay.String())
	v.Set("load", o.Load.String())
	v.Set("failfrom", strconv.Itoa(o.FailFrom))
	v.Set("failat", strconv.Itoa(o.FailAt))
	v.Set("older", strconv.FormatBool(o.Older))
	v.Set("nodraft", strconv.FormatBool(o.NoDraft))
	v.Set("segments", strconv.FormatBool(o.Segments))
	v.Set("segmenttags", strconv.FormatBool(o.SegmentTags))
	v.Set("tokenlimit", strconv.FormatBool(o.TokenLimit))
	v.Set("echo", strconv.FormatBool(o.Echo))
	v.Set("audio", strconv.FormatBool(o.RecordAudio))
	v.Set("livedrop", strconv.FormatBool(o.LiveDrop))
	v.Set("livemarkup", strconv.FormatBool(o.LiveMarkup))
	v.Set("livesegdelay", o.LiveSegDelay.String())
	v.Set("livestall", strconv.FormatBool(o.LiveStall))
	v.Set("gate", o.GateURL)
	v.Set("exitdelay", o.ExitDelay.String())
	return []string{EnvFake + "=" + v.Encode()}
}

// Enabled reports whether this process is to be a fake.
func Enabled() bool { return os.Getenv(EnvFake) != "" }

func opts() Opts {
	v, _ := url.ParseQuery(os.Getenv(EnvFake))
	o := Opts{Mode: v.Get("mode"), Log: v.Get("log"), Text: v.Get("text"), NoPromptText: v.Get("noprompttext"), WindowTexts: v["windows"], Answers: v["answers"], SentPrompt: v.Get("sentprompt"), NoGPUBinaries: v["nogpubins"]}
	o.Delay, _ = time.ParseDuration(v.Get("delay"))
	o.Load, _ = time.ParseDuration(v.Get("load"))
	o.FailFrom, _ = strconv.Atoi(v.Get("failfrom"))
	o.FailAt, _ = strconv.Atoi(v.Get("failat"))
	o.GateURL = v.Get("gate")
	o.ExitDelay, _ = time.ParseDuration(v.Get("exitdelay"))
	o.Older, _ = strconv.ParseBool(v.Get("older"))
	o.NoDraft, _ = strconv.ParseBool(v.Get("nodraft"))
	o.Segments, _ = strconv.ParseBool(v.Get("segments"))
	o.SegmentTags, _ = strconv.ParseBool(v.Get("segmenttags"))
	o.TokenLimit, _ = strconv.ParseBool(v.Get("tokenlimit"))
	o.Echo, _ = strconv.ParseBool(v.Get("echo"))
	o.RecordAudio, _ = strconv.ParseBool(v.Get("audio"))
	o.LiveDrop, _ = strconv.ParseBool(v.Get("livedrop"))
	o.LiveMarkup, _ = strconv.ParseBool(v.Get("livemarkup"))
	o.LiveSegDelay, _ = time.ParseDuration(v.Get("livesegdelay"))
	o.LiveStall, _ = strconv.ParseBool(v.Get("livestall"))
	if o.Text == "" {
		o.Text = "fake transcript"
	}
	if o.Delay <= 0 {
		o.Delay = 50 * time.Millisecond
	}
	return o
}

// Record is one line of the log.
type Record struct {
	Event  string            `json:"event"` // launch, final, live, vad-timestamps, vad-stream, shutdown
	Host   string            `json:"host,omitempty"`
	Args   []string          `json:"args,omitempty"`
	Fields map[string]string `json:"fields,omitempty"`
	// Samples is the audio a request carried (a live session: all it got).
	Samples int `json:"samples,omitempty"`
	// Audio is the Final request's PCM16 (base64), with Opts.RecordAudio.
	Audio string `json:"audio,omitempty"`
	PID   int    `json:"pid"`
	// Binary is the launch's server, its file name.
	Binary string `json:"binary,omitempty"`
}

var logMu sync.Mutex

func record(o Opts, r Record) {
	if o.Log == "" {
		return
	}
	r.PID = os.Getpid()
	b, _ := json.Marshal(r)
	logMu.Lock()
	defer logMu.Unlock()
	f, err := os.OpenFile(o.Log, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
	if err != nil {
		return
	}
	defer f.Close()
	fmt.Fprintf(f, "%s\n", b)
}

// Records reads a fake's log.
func Records(path string) []Record {
	logMu.Lock()
	defer logMu.Unlock()
	raw, _ := os.ReadFile(path)
	var out []Record
	for _, line := range strings.Split(string(raw), "\n") {
		var r Record
		if json.Unmarshal([]byte(line), &r) == nil && r.Event != "" {
			out = append(out, r)
		}
	}
	return out
}

// Of are the records of one event.
func Of(rs []Record, event string) []Record {
	var out []Record
	for _, r := range rs {
		if r.Event == event {
			out = append(out, r)
		}
	}
	return out
}

// arg is the value of flag in args.
func arg(args []string, flag string) string {
	for i := 0; i+1 < len(args); i++ {
		if args[i] == flag {
			return args[i+1]
		}
	}
	return ""
}
