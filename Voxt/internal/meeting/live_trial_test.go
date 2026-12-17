package meeting

import (
	"context"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

// The 12-14 trial: a stream the server ended refused every later Send,
// and the track heard nothing more for the rest of the meeting.
func TestLiveReopensAnEndedStream(t *testing.T) {
	fs := &liveFakeStreamer{}
	clk := &tickingClock{t: time.Unix(0, 0)}
	live := Live{Clock: clk.Now, Streamer: fs, Req: asr.StreamRequest{SampleRate: 16000}, Speech: NewSpeech(16000, nil), ReopenEnded: true}
	ctx := context.Background()
	if err := live.Open(ctx); err != nil {
		t.Fatal(err)
	}
	clk.advance(time.Minute) // a stream that ran a while
	ended := fs.streams[0]
	ended.mu.Lock()
	ended.done = true // what the omni stream does once its socket ends: refuse Sends, close its events
	close(ended.events)
	ended.mu.Unlock()
	frame := speechPCM(100*time.Millisecond, 16000)
	if err := live.Push(ctx, frame); err == nil {
		t.Fatal("the ended stream's error was not reported")
	}
	if err := live.Push(ctx, frame); err != nil {
		t.Fatalf("still failing after the stream ended: %v", err)
	}
	// A Send that fails once, its stream still open, keeps the stream.
	fs.streams[1].mu.Lock()
	fs.streams[1].closed = true
	fs.streams[1].mu.Unlock()
	if err := live.Push(ctx, frame); err == nil || len(fs.streams) != 2 {
		t.Fatalf("a failed Send on an open stream: %v, %d streams", err, len(fs.streams))
	}
	fs.streams[1].mu.Lock()
	fs.streams[1].closed = false
	fs.streams[1].mu.Unlock()
	if err := live.Push(ctx, frame); err != nil {
		t.Fatalf("still failing after the stream ended: %v", err)
	}
	fs.mu.Lock()
	defer fs.mu.Unlock()
	if len(fs.streams) != 2 || len(fs.streams[1].data) != 2*len(frame) {
		t.Fatalf("no new stream took the audio: %d streams", len(fs.streams))
	}
}

// The trial's recognition stayed "en" after the spoken language changed:
// rotations reused the request the track was built with.
func TestLiveFollowsSpokenLanguageChange(t *testing.T) {
	fs := &liveFakeStreamer{}
	clk := &tickingClock{t: time.Unix(0, 0)}
	lang := "en"
	var opened []string
	live := Live{Clock: clk.Now, Streamer: fs, Req: asr.StreamRequest{SampleRate: 16000, Lang: "en"}, Speech: NewSpeech(16000, nil),
		LangNow: func() string { return lang }, OnOpen: func(l string) { opened = append(opened, l) }}
	ctx := context.Background()
	if err := live.Open(ctx); err != nil {
		t.Fatal(err)
	}
	lang = "zh"
	for range 3 {
		clk.advance(100 * time.Millisecond)
		if err := live.Push(ctx, speechPCM(100*time.Millisecond, 16000)); err != nil {
			t.Fatal(err)
		}
	}
	fs.mu.Lock()
	defer fs.mu.Unlock()
	if last := fs.reqs[len(fs.reqs)-1]; len(fs.reqs) < 2 || last.Lang != "zh" {
		t.Fatalf("streams opened with %+v, want a new one in zh", fs.reqs)
	}
	if len(opened) < 2 || opened[0] != "en" || opened[len(opened)-1] != "zh" {
		t.Fatalf("OnOpen saw %v", opened)
	}
}

func TestCaptionDiagLineNamesStepsNotText(t *testing.T) {
	now := time.Unix(100, 0)
	var d captionDiag
	mic := d.track(SourceMic)
	mic.pcm, mic.loud, mic.lang = now, now.Add(-2*time.Second), "zh"
	d.queued, d.published, d.timeouts = 3, 2, 1
	got := d.line(now, ModeRecording, 1)
	want := `captions: mic[lang="zh" pcm=0s loud=2s speech=- asr=- commit=- errors=0] queue=1 queued=3 returned=0 published=2 failed=0 timeouts=1 dropped=0 publish=- rendered= -`
	if got != want {
		t.Fatalf("line\n got %s\nwant %s", got, want)
	}
}

type langFile struct{ langs []string }

func (*langFile) Caps() asr.Caps { return asr.Caps{File: true} }
func (f *langFile) Transcribe(_ context.Context, req asr.FileRequest) (asr.Result, error) {
	f.langs = append(f.langs, req.Lang)
	return asr.Result{}, nil // no text: nothing to commit
}

// Captions from a model that transcribes cut pieces follow a spoken
// language changed mid-meeting too; an ordinary meeting keeps its own.
func TestFileTrackFollowsSpokenLanguageChange(t *testing.T) {
	m := NewManager(Config{})
	f := &langFile{}
	tr := &trackTranscriber{mgr: m, src: SourceMic, file: scriptedFile{FileTranscriber: f}, fileReq: asr.FileRequest{Lang: "en"}}
	m.SetSpeechLang("zh") // an ordinary meeting
	tr.transcribeFile(context.Background(), Utterance{End: time.Second})
	m.captions = make(chan captionJob, 1) // captions
	m.SetSpeechLang("zh")
	tr.transcribeFile(context.Background(), Utterance{End: time.Second})
	if len(f.langs) != 2 || f.langs[0] != "en" || f.langs[1] != "zh" {
		t.Fatalf("pieces asked in %v", f.langs)
	}
}

// Review of #5312: a service that accepted and then ended each stream got a
// new one at every chunk, 101 in 10 s of audio.
func TestLiveWaitsBeforeReopeningAStreamThatEndsAtOnce(t *testing.T) {
	fs := &liveFakeStreamer{endAll: true}
	clk := &tickingClock{t: time.Unix(0, 0)}
	live := Live{Clock: clk.Now, Streamer: fs, Req: asr.StreamRequest{SampleRate: 16000}, Speech: NewSpeech(16000, nil), ReopenEnded: true}
	ctx := context.Background()
	if err := live.Open(ctx); err != nil {
		t.Fatal(err)
	}
	for range 100 {
		clk.advance(100 * time.Millisecond)
		_ = live.Push(ctx, speechPCM(100*time.Millisecond, 16000))
	}
	fs.mu.Lock()
	n := len(fs.streams)
	fs.mu.Unlock()
	// 1 s, then 2, 4: four or five opens in 10 s.
	if n > 6 {
		t.Fatalf("%d streams opened in 10 s of audio", n)
	}
	if live.timeline != 10*time.Second {
		t.Fatalf("timeline %v, want the waiting audio's time to pass", live.timeline)
	}
}

// Review of #5312: told Chinese and hearing Chinese, a stream reopened as
// Chinese after the user picked Automatic.
func TestLiveAutomaticForgetsTheLastLanguage(t *testing.T) {
	fs := &liveFakeStreamer{heard: "zh"}
	clk := &tickingClock{t: time.Unix(0, 0)}
	lang := "zh"
	live := Live{Clock: clk.Now, Streamer: fs, Req: asr.StreamRequest{SampleRate: 16000, Lang: "zh"}, Speech: NewSpeech(16000, nil),
		LangNow: func() string { return lang }}
	ctx := context.Background()
	if err := live.Open(ctx); err != nil {
		t.Fatal(err)
	}
	lang = ""
	for range 3 {
		clk.advance(100 * time.Millisecond)
		if err := live.Push(ctx, speechPCM(100*time.Millisecond, 16000)); err != nil {
			t.Fatal(err)
		}
	}
	fs.mu.Lock()
	defer fs.mu.Unlock()
	if last := fs.reqs[len(fs.reqs)-1]; len(fs.reqs) < 2 || last.Lang != "" {
		t.Fatalf("streams opened with %+v, want the last to detect", fs.reqs)
	}
}

// An ordinary meeting is as before captions: its ended stream is not
// opened again (ReopenEnded is the captions' only).
func TestLiveOrdinaryMeetingKeepsItsEndedStream(t *testing.T) {
	fs := &liveFakeStreamer{endAll: true}
	clk := &tickingClock{t: time.Unix(0, 0)}
	live := Live{Clock: clk.Now, Streamer: fs, Req: asr.StreamRequest{SampleRate: 16000}, Speech: NewSpeech(16000, nil)}
	ctx := context.Background()
	if err := live.Open(ctx); err != nil {
		t.Fatal(err)
	}
	for range 50 {
		clk.advance(100 * time.Millisecond)
		_ = live.Push(ctx, speechPCM(100*time.Millisecond, 16000))
	}
	fs.mu.Lock()
	defer fs.mu.Unlock()
	if len(fs.streams) != 1 {
		t.Fatalf("an ordinary meeting opened %d streams", len(fs.streams))
	}
}

// Review of #5312: a caption cut at a comma lost the rest of its sentence
// once the speaker stopped, as if the rest were words over silence.
func TestCaptionCutKeepsTheRestOfTheSentence(t *testing.T) {
	for _, text := range []string{"我们周五发布，不是今天。", "We ship on Friday, not today."} {
		fs := &liveFakeStreamer{partial: text}
		clk := &tickingClock{t: time.Unix(0, 0)}
		var got []string
		live := Live{Clock: clk.Now, Streamer: fs, Req: asr.StreamRequest{SampleRate: 16000}, Speech: NewSpeech(16000, nil),
			committer: Committer{captionLimit: 3 * time.Second}, OnCommit: func(s Segment) { got = append(got, s.Text) }}
		ctx := context.Background()
		if err := live.Open(ctx); err != nil {
			t.Fatal(err)
		}
		push := func(pcm func(time.Duration, int) []byte, n int) {
			for range n {
				clk.advance(100 * time.Millisecond)
				if err := live.Push(ctx, pcm(100*time.Millisecond, 16000)); err != nil {
					t.Fatal(err)
				}
			}
		}
		push(speechPCM, 27)
		push(silencePCM, 30)
		if strings.Join(got, "") != strings.ReplaceAll(text, ", ", ",") && strings.Join(got, " ") != text {
			t.Errorf("%q committed as %q", text, got)
		}
	}
}

// Review of #5312: once its stream ended, a server that refused every new
// one got an Open at each chunk (90 in 10 s), and the audio's time stood still.
func TestLiveWaitsWhileTheServerRefusesNewStreams(t *testing.T) {
	fs := &liveFakeStreamer{refuse: true}
	clk := &tickingClock{t: time.Unix(0, 0)}
	live := Live{Clock: clk.Now, Streamer: fs, Req: asr.StreamRequest{SampleRate: 16000}, Speech: NewSpeech(16000, nil), ReopenEnded: true}
	ctx := context.Background()
	if err := live.Open(ctx); err != nil {
		t.Fatal(err)
	}
	clk.advance(time.Minute)
	ended := fs.streams[0]
	ended.mu.Lock()
	ended.done = true
	close(ended.events)
	ended.mu.Unlock()
	start := live.timeline
	for range 100 {
		clk.advance(100 * time.Millisecond)
		_ = live.Push(ctx, speechPCM(100*time.Millisecond, 16000))
	}
	fs.mu.Lock()
	defer fs.mu.Unlock()
	if n := len(fs.reqs); n > 6 {
		t.Fatalf("%d opens in 10 s of audio", n)
	}
	if got := live.timeline - start; got != 10*time.Second {
		t.Fatalf("timeline moved %v, want 10s", got)
	}
}

// Review of #5312: the language changed while the stream was down; the
// first stream reopened in the old one.
func TestLiveReopensInTheLanguageChosenWhileDown(t *testing.T) {
	fs := &liveFakeStreamer{endAll: true}
	clk := &tickingClock{t: time.Unix(0, 0)}
	lang := "en"
	live := Live{Clock: clk.Now, Streamer: fs, Req: asr.StreamRequest{SampleRate: 16000, Lang: "en"}, Speech: NewSpeech(16000, nil),
		ReopenEnded: true, LangNow: func() string { return lang }}
	ctx := context.Background()
	if err := live.Open(ctx); err != nil {
		t.Fatal(err)
	}
	clk.advance(100 * time.Millisecond)
	_ = live.Push(ctx, speechPCM(100*time.Millisecond, 16000)) // ends at once: waits 1 s
	fs.mu.Lock()
	before := len(fs.reqs)
	fs.mu.Unlock()
	lang = "zh"
	for range 30 {
		clk.advance(100 * time.Millisecond)
		_ = live.Push(ctx, speechPCM(100*time.Millisecond, 16000))
	}
	fs.mu.Lock()
	defer fs.mu.Unlock()
	if len(fs.reqs) == before {
		t.Fatal("no stream reopened")
	}
	for _, r := range fs.reqs[before:] {
		if r.Lang != "zh" {
			t.Fatalf("reopened with %+v after the change to zh", fs.reqs[before:])
		}
	}
}
