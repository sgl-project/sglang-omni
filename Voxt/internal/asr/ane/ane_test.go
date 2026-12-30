package ane

import (
	"bufio"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

// TestMain doubles as a fake voxtnew-ane when ANE_FAKE is set. Per stream: a
// partial per audio frame (the pieces' text, then its bytes so far), a piece per second of audio
// ("s<n>" cumulative), the final at F with the stream's language. Each
// stereo frame is a piece by the next speaker, numbered from 0 per stream. Modes:
// late says ready at the first frame, die exits at the first audio, flood
// sends 200 pieces before a final.
func TestMain(m *testing.M) {
	if mode := os.Getenv("ANE_FAKE"); mode != "" {
		fakeServe(mode)
		os.Exit(0)
	}
	os.Exit(m.Run())
}

func fakeServe(mode string) {
	out := bufio.NewWriter(os.Stdout)
	say := func(v map[string]any) {
		b, _ := json.Marshal(v)
		_, _ = out.Write(append(b, '\n'))
		_ = out.Flush()
	}
	ready := func() { say(map[string]any{"ev": "ready", "model": "fake"}) }
	if mode != "late" {
		ready()
	}
	type st struct {
		lang  string
		bytes int
		text  string
	}
	streams := map[byte]*st{}
	in := bufio.NewReader(os.Stdin)
	for first := true; ; first = false {
		var h [6]byte
		if _, err := io.ReadFull(in, h[:]); err != nil {
			return
		}
		p := make([]byte, binary.LittleEndian.Uint32(h[2:]))
		if _, err := io.ReadFull(in, p); err != nil {
			return
		}
		if first && mode == "late" {
			ready()
		}
		id := h[1]
		s := streams[id]
		switch h[0] {
		case 'O':
			lang, key, _ := strings.Cut(string(p), "\n")
			streams[id] = &st{lang: lang}
			fmt.Fprintf(os.Stderr, "stream %d meeting %q\n", id, key)
		case 'C':
			fmt.Fprintf(os.Stderr, "stream %d channels %d\n", id, p[0])
		case 'S':
			say(map[string]any{"ev": "piece", "stream": id, "text": "", "start": 0, "end": 1, "speaker": s.bytes, "me": false})
			s.bytes++
		case 'A':
			if mode == "die" {
				os.Exit(1)
			}
			before := s.bytes / 32000
			s.bytes += len(p)
			for k := before + 1; k <= s.bytes/32000; k++ {
				s.text = strings.TrimSpace(s.text + fmt.Sprintf(" s%d", k))
				say(map[string]any{"ev": "piece", "stream": id, "text": s.text, "start": k - 1, "end": k})
			}
			say(map[string]any{"ev": "partial", "stream": id, "text": strings.TrimSpace(s.text + " " + fmt.Sprint(s.bytes))})
		case 'F':
			if mode == "flood" {
				for k := range 200 {
					say(map[string]any{"ev": "piece", "stream": id, "text": fmt.Sprint(k), "start": 0, "end": 1})
				}
			}
			say(map[string]any{"ev": "final", "stream": id, "text": s.text + "|" + fmt.Sprint(s.bytes), "lang": s.lang})
			fmt.Fprintf(os.Stderr, "stream %d ends\n", id)
			delete(streams, id)
		case 'X':
			fmt.Fprintf(os.Stderr, "stream %d abandoned\n", id)
			delete(streams, id)
		}
	}
}

// fake is an Engine on the fake process; its log lines go to the returned func.
func fake(t *testing.T, mode string) (*Engine, func() []string) {
	t.Helper()
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	t.Setenv("ANE_FAKE", mode)
	var mu sync.Mutex
	var logs []string
	e := &Engine{Bin: exe, Dir: "unused", Log: func(s string) { mu.Lock(); logs = append(logs, s); mu.Unlock() }}
	t.Cleanup(e.Close)
	return e, func() []string { mu.Lock(); defer mu.Unlock(); return append([]string(nil), logs...) }
}

// waitLog waits for a line with want on the process's standard error, which
// its own goroutine reads.
func waitLog(t *testing.T, logs func() []string, want string) {
	t.Helper()
	deadline := time.After(10 * time.Second)
	for !strings.Contains(strings.Join(logs(), "\n"), want) {
		select {
		case <-deadline:
			t.Fatalf("log = %q, want %q", logs(), want)
		case <-time.After(time.Millisecond):
		}
	}
}

// drain reads st's events until it closes.
func drain(t *testing.T, st asr.Stream) []asr.Event {
	t.Helper()
	var evs []asr.Event
	timeout := time.After(10 * time.Second)
	for {
		select {
		case ev, ok := <-st.Events():
			if !ok {
				return evs
			}
			evs = append(evs, ev)
		case <-timeout:
			t.Fatal("events did not close")
		}
	}
}

func open(t *testing.T, e *Engine, lang string) asr.Stream {
	t.Helper()
	st, err := e.Open(context.Background(), asr.StreamRequest{Lang: lang})
	if err != nil {
		t.Fatal(err)
	}
	return st
}

func TestStreamsShareTheProcess(t *testing.T) {
	e, logs := fake(t, "ok")
	a, b := open(t, e, "zh-Hans"), open(t, e, "en")
	if pa, pb := a.(*stream).p, b.(*stream).p; pa != pb || a.(*stream).id == b.(*stream).id {
		t.Fatalf("streams on processes %p, %p with ids %d, %d: want one process, two ids", pa, pb, a.(*stream).id, b.(*stream).id)
	}
	_ = a.Send(make([]byte, 48000))
	_ = b.Send(make([]byte, 6400))
	_ = a.Send(make([]byte, 32000))
	_ = a.Finish()
	_ = b.Finish()
	evs := drain(t, a)
	var pieces []asr.Event
	for _, ev := range evs {
		if ev.Kind == asr.EventPiece {
			pieces = append(pieces, ev)
		}
	}
	if len(pieces) != 2 || pieces[0].Text != "s1" || pieces[0].Result.Duration != time.Second ||
		pieces[1].Text != "s1 s2" || pieces[1].Result.Duration != 2*time.Second {
		t.Fatalf("pieces = %+v, want s1 at 1s, s1 s2 at 2s", pieces)
	}
	last := evs[len(evs)-1]
	if last.Kind != asr.EventFinal || last.Text != "s1 s2|80000" || last.Result.Lang != "zh" || last.Result.Duration != 2500*time.Millisecond {
		t.Fatalf("a's last event = %+v, want final s1 s2|80000 in zh over 2.5s", last)
	}
	if last := drain(t, b); last[len(last)-1].Text != "|6400" || last[len(last)-1].Result.Lang != "en" {
		t.Fatalf("b's events = %+v, want final |6400 in en", last)
	}
	if got := a.(asr.Salvager).Salvage(); got != "s1 s2 80000" {
		t.Fatalf("Salvage = %q, want the last partial's text", got)
	}
	waitLog(t, logs, "stream 1 ends")
}

func TestOpenWaitsForTheModels(t *testing.T) {
	e, _ := fake(t, "late")
	// The fake says ready only after a frame: Open's own frame.
	st := open(t, e, "")
	if err := e.Start(context.Background()); err != nil {
		t.Fatalf("Start after ready = %v", err)
	}
	_ = st.Send(make([]byte, 640))
	_ = st.Finish()
	if evs := drain(t, st); evs[len(evs)-1].Text != "|640" {
		t.Fatalf("events = %+v, want final |640", evs)
	}
}

func TestOpenGivesUpWithItsContext(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("the stand-in server is a shell script, and the Neural Engine is the Mac's")
	}
	e, _ := fake(t, "late")
	// Reads its input, never says ready. Plain /bin/cat would take "serve"
	// as a file name and exit, so Open could fail on the broken pipe instead.
	e.Bin = filepath.Join(t.TempDir(), "silent")
	if err := os.WriteFile(e.Bin, []byte("#!/bin/sh\nexec cat >/dev/null\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := e.Open(ctx, asr.StreamRequest{}); !errors.Is(err, context.Canceled) {
		t.Fatalf("Open = %v, want context.Canceled", err)
	}
	if n := e.p.open(); n != 0 {
		t.Fatalf("%d streams left open", n)
	}
}

func TestAProcessThatDiesEndsItsStreamsAndRestarts(t *testing.T) {
	e, _ := fake(t, "die")
	st := open(t, e, "")
	first := e.p
	_ = st.Send(make([]byte, 640))
	evs := drain(t, st)
	var ae *asr.Error
	if last := evs[len(evs)-1]; last.Kind != asr.EventError || !errors.As(last.Err, &ae) || !ae.Retryable {
		t.Fatalf("last event = %+v, want a retryable error", last)
	}
	t.Setenv("ANE_FAKE", "ok")
	st = open(t, e, "")
	if e.p == first {
		t.Fatal("Open after the exit reused the dead process")
	}
	_ = st.Finish()
	if evs := drain(t, st); evs[len(evs)-1].Kind != asr.EventFinal {
		t.Fatalf("events = %+v, want a final", evs)
	}
}

func TestCloseAbandonsTheStream(t *testing.T) {
	e, logs := fake(t, "ok")
	st := open(t, e, "")
	st.Close()
	st.Close()
	if evs := drain(t, st); len(evs) != 0 {
		t.Fatalf("events after Close = %+v, want none", evs)
	}
	// The next stream's final comes after the fake read the abandon.
	next := open(t, e, "")
	_ = next.Finish()
	drain(t, next)
	waitLog(t, logs, "stream 1 abandoned")
	if err := st.Send([]byte{1, 2}); err != nil {
		t.Fatalf("Send after Close = %v", err)
	}
}

func TestIdleStopsTheProcess(t *testing.T) {
	e, _ := fake(t, "ok")
	e.Idle = time.Millisecond
	st := open(t, e, "")
	p := e.p
	_ = st.Finish()
	drain(t, st)
	select {
	case <-p.ready:
	default:
		t.Fatal("not ready")
	}
	deadline := time.After(10 * time.Second)
	for p.deadErr() == nil {
		select {
		case <-deadline:
			t.Fatal("the idle process is still up")
		case <-time.After(time.Millisecond):
		}
	}
	if st := open(t, e, ""); st.(*stream).p == p {
		t.Fatal("Open after the stop reused the stopped process")
	}
}

func TestTranscribe(t *testing.T) {
	e, _ := fake(t, "flood")
	// 200 pieces come before the final, and nothing reads them meanwhile.
	res, err := e.Transcribe(context.Background(), asr.FileRequest{Audio: make([]byte, 32000), Format: "pcm", Lang: "ja"})
	if err != nil || res.Text != "s1|32000" || res.Lang != "ja" || res.Duration != time.Second {
		t.Fatalf("Transcribe = %+v, %v; want s1|32000 in ja over 1s", res, err)
	}
	if _, err := e.Transcribe(context.Background(), asr.FileRequest{Format: "wav"}); err == nil {
		t.Fatal("a WAV request was accepted")
	}
}

func TestLangCode(t *testing.T) {
	for in, want := range map[string]string{"zh-Hans": "zh", " EN ": "en", "": "", "ja": "ja"} {
		if got := langCode(in); got != want {
			t.Errorf("langCode(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestArgs(t *testing.T) {
	e := &Engine{Dir: "/hub/nano"}
	if got := strings.Join(e.args(), " "); got != "serve /hub/nano" {
		t.Errorf("args = %q", got)
	}
	e.VAD = "/hub/silero"
	if got := strings.Join(e.args(), " "); got != "serve /hub/nano /hub/silero" {
		t.Errorf("args with Silero = %q, want its folder last", got)
	}
	e.Diar = "/hub/diar"
	if got := strings.Join(e.args(), " "); got != "serve /hub/nano /hub/silero /hub/diar" {
		t.Errorf("args with the diarizer = %q", got)
	}
}

// TestPieceSpeakers: a stereo piece names its speaker by arrival from 1, "me" for the microphone's.
func TestPieceSpeakers(t *testing.T) {
	k, me, other := 1, true, false
	if got := (message{Speaker: &k, Me: &me}).speakers(nil, true); len(got) != 1 || got[0].Speaker != "me" {
		t.Errorf("my piece: %+v", got)
	}
	if got := (message{Speaker: &k, Me: &other, Start: 1, End: 2}).speakers(nil, true); len(got) != 1 || got[0].Speaker != "s2" || got[0].End != 2*time.Second {
		t.Errorf("speaker 1's piece: %+v", got)
	}
	spk := &speakers{}
	if (message{Speaker: &k, Me: &me}).speakers(spk, true); spk.seen != 0 {
		t.Errorf("my piece took number %d: a new process would skip it", spk.seen)
	}
	// A partial's new speaker is a preview until a piece names it (main's ~N).
	theirs := message{Speaker: &k, Me: &other}
	if got := theirs.speakers(spk, false); got[0].Speaker != "~2" || spk.seen != 0 {
		t.Errorf("a new speaker's partial: %+v, seen %d", got, spk.seen)
	}
	if got := theirs.speakers(spk, true); got[0].Speaker != "s2" || spk.seen != 2 {
		t.Errorf("its piece: %+v, seen %d", got, spk.seen)
	}
	if got := theirs.speakers(spk, false); got[0].Speaker != "s2" {
		t.Errorf("a named speaker's partial: %+v", got)
	}
	if got := (message{Me: &me}).speakers(nil, true); len(got) != 1 || got[0].Speaker != "me" {
		t.Errorf("my piece without system audio: %+v", got)
	}
	if got := (message{}).speakers(nil, true); got != nil {
		t.Errorf("a mono piece: %+v", got)
	}
}

// meetingPieces opens a stereo stream of meeting key, sends n frames and
// returns its pieces' speakers.
func meetingPieces(t *testing.T, e *Engine, key string, n int) []string {
	t.Helper()
	st, err := e.Stereo().Open(context.Background(), asr.StreamRequest{Speakers: key})
	if err != nil {
		t.Fatal(err)
	}
	for range n {
		_ = st.Send(make([]byte, 4))
	}
	_ = st.Finish()
	var got []string
	for _, ev := range drain(t, st) {
		if ev.Kind == asr.EventPiece {
			got = append(got, ev.Result.Segments[0].Speaker)
		}
	}
	return got
}

// TestAMeetingsSpeakersGoOn: the process keeps a meeting's speakers from
// one stream to the next; a new process numbers after the old one's.
func TestAMeetingsSpeakersGoOn(t *testing.T) {
	e, logs := fake(t, "ok")
	if got := meetingPieces(t, e, "m1", 2); strings.Join(got, " ") != "s1 s2" {
		t.Fatalf("first stream = %q", got)
	}
	waitLog(t, logs, `meeting "m1"`)
	if got := meetingPieces(t, e, "m1", 1); strings.Join(got, " ") != "s1" {
		t.Fatalf("on the same process = %q, want the process's own numbers", got)
	}
	e.Close()
	if got := meetingPieces(t, e, "m1", 2); strings.Join(got, " ") != "s3 s4" {
		t.Fatalf("on a new process = %q, want s3 s4 after the old process's two", got)
	}
	if got := meetingPieces(t, e, "m2", 1); strings.Join(got, " ") != "s1" {
		t.Fatalf("another meeting = %q, want s1", got)
	}
}

// TestHoldKeepsTheProcessUp: a held process outlives Idle with no stream.
func TestHoldKeepsTheProcessUp(t *testing.T) {
	e, _ := fake(t, "ok")
	e.Idle = time.Millisecond
	e.Hold(true)
	meetingPieces(t, e, "m1", 1) // its stream has ended: the process has none
	e.mu.Lock()
	p, armed := e.p, e.stop != nil
	e.mu.Unlock()
	if armed || p.deadErr() != nil {
		t.Fatal("the held process is set to stop")
	}
	e.Hold(false)
	deadline := time.After(10 * time.Second)
	for p.deadErr() == nil {
		select {
		case <-deadline:
			t.Fatal("the released process is still up")
		case <-time.After(time.Millisecond):
		}
	}
	e.mu.Lock()
	kept := e.meetings != nil
	e.mu.Unlock()
	if kept {
		t.Fatal("the meetings' speakers outlived the hold")
	}
}

// TestChannels: a stereo stream is told which channels carry audio ('C');
// a mono stream has no channels to tell.
func TestChannels(t *testing.T) {
	e, logs := fake(t, "ok")
	ctx := context.Background()
	st, err := e.Stereo().Open(ctx, asr.StreamRequest{Speakers: "m1"})
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	mono, err := e.Open(ctx, asr.StreamRequest{})
	if err != nil {
		t.Fatal(err)
	}
	defer mono.Close()
	if err := st.(asr.ChannelSetter).SetChannels(false, true); err != nil {
		t.Fatal(err)
	}
	waitLog(t, logs, "channels 2")
	_ = mono.(asr.ChannelSetter).SetChannels(true, true)
	_ = st.(asr.ChannelSetter).SetChannels(true, true)
	waitLog(t, logs, "channels 3")
	if n := strings.Count(strings.Join(logs(), "\n"), "channels"); n != 2 {
		t.Errorf("%d channel frames, want the stereo stream's 2: %q", n, logs())
	}
}
