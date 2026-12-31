package main

// `Voxt transcribe FILE` (docs/transcribe.md): an audio file, or the
// sound of a video, to SRT or text with Transcribe's speech model. The
// command decodes the file with the system codecs, so the app needs
// no access to the user's folders, and sends the audio to the running app
// over internal/fileasr's socket. Its messages are English, as the app's
// other developer commands.

import (
	"bytes"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/fileasr"
)

// exitUnreadable: the file has no sound macOS can read (the other codes
// are history_cli.go's).
const exitUnreadable = 5

const transcribeUsage = `usage:
  Voxt transcribe [--format srt|txt] [-o OUT] [--lang CODE] [--speakers] FILE
FILE is an audio file or a video (m4a, mp3, wav, aiff, caf, mp4, mov…);
OUT "-" or none writes to standard output. --speakers starts each cue
with its speaker ("Speaker 1: "); it needs MOSS-Transcribe-Diarize as
Transcribe's speech model.`

func runTranscribeCLI(args []string) int {
	return transcribeCLI(args, os.Stdout, os.Stderr, filepath.Join(filepath.Dir(historySocketPath()), fileasr.SocketName), decodeAudio)
}

func transcribeCLI(args []string, stdout, stderr io.Writer, socket string, decode func(string) ([]byte, error)) int {
	fs := flag.NewFlagSet("transcribe", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	format := fs.String("format", fileasr.FormatSRT, "")
	out := fs.String("o", "-", "")
	lang := fs.String("lang", "", "")
	speakers := fs.Bool("speakers", false, "")
	// Options may come after FILE too: flag stops at the first argument.
	var files []string
	for {
		if err := fs.Parse(args); err != nil {
			fmt.Fprintln(stderr, transcribeUsage)
			return exitUsage
		}
		if fs.NArg() == 0 {
			break
		}
		files, args = append(files, fs.Arg(0)), fs.Args()[1:]
	}
	if len(files) != 1 {
		fmt.Fprintln(stderr, transcribeUsage)
		return exitUsage
	}
	if *format != fileasr.FormatSRT && *format != fileasr.FormatText {
		fmt.Fprintf(stderr, "unknown format %q\n%s\n", *format, transcribeUsage)
		return exitUsage
	}
	in := files[0]
	pcm, err := decode(in)
	if err != nil {
		fmt.Fprintf(stderr, "Cannot read the sound of %s: %v\n", in, err)
		return exitUnreadable
	}
	total := time.Duration(len(pcm)/2) * time.Second / asr.SampleRate
	var segs []fileasr.Segment
	shown, done := false, time.Duration(0)
	// Only forward: with --speakers the segments come after the work is done.
	progress := func(at time.Duration) {
		if shown && at < done {
			return
		}
		shown, done = true, at
		fmt.Fprintf(stderr, "\r%s of %s", hms(at), hms(total))
	}
	each := func(s fileasr.Segment) error {
		segs = append(segs, s)
		progress(s.End)
		return nil
	}
	if *speakers {
		// The segments come together at the end: the parts done say how far it is.
		err = fileasr.TranscribeSpeakers(socket, *lang, pcm, each, func(done float64) { progress(time.Duration(done * float64(total))) })
	} else {
		err = fileasr.Transcribe(socket, *lang, pcm, each)
	}
	if shown {
		fmt.Fprintln(stderr)
	}
	switch {
	case errors.Is(err, fileasr.ErrUnavailable):
		fmt.Fprintln(stderr, "Voxt is not running. Open Voxt, then run the command again.")
		return exitUnavailable
	case err != nil:
		fmt.Fprintf(stderr, "Transcription stopped: %v\n", err)
		return exitInterrupted
	case len(segs) == 0:
		fmt.Fprintln(stderr, "No speech was found.")
	}
	// Written only now: a failed run leaves no half file behind.
	var b bytes.Buffer
	fileasr.Write(&b, segs, *format)
	if *out == "-" {
		stdout.Write(b.Bytes())
		return exitOK
	}
	if err := os.WriteFile(*out, b.Bytes(), 0o644); err != nil {
		fmt.Fprintf(stderr, "Cannot write %s: %v\n", *out, err)
		return exitInterrupted
	}
	return exitOK
}

// hms is d as H:MM:SS.
func hms(d time.Duration) string {
	s := int(d.Seconds())
	return fmt.Sprintf("%d:%02d:%02d", s/3600, s/60%60, s%60)
}
