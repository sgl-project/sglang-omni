package main

// With VOXTNEW_SGLIVE_SPEAK=1, macOS reads the answer of an SGLive task aloud
// (docs/sglive.md).

import (
	"context"
	"log"
	"os/exec"
	"strings"
	"unicode"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
)

const sgliveSpeakEnv = "VOXTNEW_SGLIVE_SPEAK"

type answerVoice struct {
	// sayAnswer reads an answer aloud until its context ends; nil is silent.
	sayAnswer func(ctx context.Context, text string) error
	hush      context.CancelFunc // ends the last reading
}

// speakAnswer follows a task that took words or ended. It reads the answer
// aloud, unless Voxt records: the microphone would hear the voice.
func (a *app) speakAnswer(snap harness.Snapshot) {
	a.silenceAnswer()
	if a.sayAnswer == nil || snap.State != harness.Waiting || snap.Result == "" || a.quitting || a.sess.State == session.Recording || a.meetingRecords() {
		return
	}
	ctx, hush := context.WithCancel(context.Background())
	a.hush = hush
	say := a.sayAnswer
	go func() {
		defer hush()
		if err := say(ctx, snap.Result); err != nil && ctx.Err() == nil {
			log.Printf("tasks: could not read the answer aloud: %v", err)
		}
	}()
}

func (a *app) silenceForRecording(_, s session.Snapshot) {
	if s.State == session.Recording {
		a.silenceAnswer()
	}
}

func (a *app) silenceAnswer() {
	if a.hush != nil {
		a.hush()
		a.hush = nil
	}
}

func sayAloud(ctx context.Context, text string) error {
	cmd := exec.CommandContext(ctx, "/usr/bin/say", sayArgs(text)...)
	cmd.Stdin = strings.NewReader(text)
	return cmd.Run()
}

// sayArgs picks the voice: an English system voice skips Chinese text.
func sayArgs(text string) []string {
	args := []string{"-f", "-"} // the text comes from stdin, so it cannot be an option
	if strings.ContainsFunc(text, func(r rune) bool { return unicode.Is(unicode.Han, r) }) {
		args = append(args, "-v", "Tingting")
	}
	return args
}
