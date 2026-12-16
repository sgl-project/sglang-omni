package meeting

import (
	"context"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

// The 12-14 trial: a stream the server ended refused every later Send,
// and the track heard nothing more for the rest of the meeting.
func TestLiveReopensAnEndedStream(t *testing.T) {
	fs := &liveFakeStreamer{}
	live := Live{Clock: time.Now, Streamer: fs, Req: asr.StreamRequest{SampleRate: 16000}, Speech: NewSpeech(16000, nil)}
	ctx := context.Background()
	if err := live.Open(ctx); err != nil {
		t.Fatal(err)
	}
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

// A model that transcribes cut pieces follows a spoken language changed mid-meeting too.
func TestFileTrackFollowsSpokenLanguageChange(t *testing.T) {
	m := NewManager(Config{})
	f := &langFile{}
	tr := &trackTranscriber{mgr: m, src: SourceMic, file: scriptedFile{FileTranscriber: f}, fileReq: asr.FileRequest{Lang: "en"}}
	tr.transcribeFile(context.Background(), Utterance{End: time.Second})
	m.SetSpeechLang("zh")
	tr.transcribeFile(context.Background(), Utterance{End: time.Second})
	if len(f.langs) != 2 || f.langs[0] != "en" || f.langs[1] != "zh" {
		t.Fatalf("pieces asked in %v", f.langs)
	}
}

// A stream already running takes the caption limit the card turns on.
func TestLiveTakesTheCaptionLimitNow(t *testing.T) {
	fs := &liveFakeStreamer{}
	clk := &tickingClock{t: time.Unix(0, 0)}
	var limit time.Duration
	live := Live{Clock: clk.Now, Streamer: fs, Req: asr.StreamRequest{SampleRate: 16000, Lang: "en"}, Speech: NewSpeech(16000, nil),
		LimitNow: func() time.Duration { return limit }}
	ctx := context.Background()
	if err := live.Open(ctx); err != nil {
		t.Fatal(err)
	}
	limit = 3 * time.Second
	if err := live.Push(ctx, speechPCM(100*time.Millisecond, 16000)); err != nil {
		t.Fatal(err)
	}
	if live.committer.captionLimit != limit {
		t.Fatalf("committer limit %v, want %v", live.committer.captionLimit, limit)
	}
}
