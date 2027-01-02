package local

import (
	"context"
	"errors"
	"sync"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

type chatFunc func(context.Context, llm.Request) (llm.Response, error)

func (f chatFunc) Chat(ctx context.Context, req llm.Request) (llm.Response, error) {
	return f(ctx, req)
}

func queueRequest(text string) llm.Request {
	return llm.Request{Messages: []llm.Message{{Role: llm.User, Content: text}}}
}

func TestQueuePreemptsBackgroundLLMAndRetriesOnce(t *testing.T) {
	q := NewQueue()
	started := make(chan struct{})
	var once sync.Once
	var calls int
	chat := q.WrapChat(chatFunc(func(ctx context.Context, req llm.Request) (llm.Response, error) {
		if req.Messages[0].Content == "user" {
			return llm.Response{Text: "user answer"}, nil
		}
		calls++
		if calls == 1 {
			once.Do(func() { close(started) })
			<-ctx.Done()
			return llm.Response{}, ctx.Err()
		}
		return llm.Response{Text: "meeting done"}, nil
	}))
	type result struct {
		resp llm.Response
		err  error
	}
	done := make(chan result, 1)
	go func() {
		resp, err := chat.Chat(Background(context.Background()), queueRequest("meeting"))
		done <- result{resp: resp, err: err}
	}()
	select {
	case <-started:
	case <-time.After(5 * time.Second):
		t.Fatal("the background request did not start")
	}
	user, err := chat.Chat(context.Background(), queueRequest("user"))
	if err != nil || user.Text != "user answer" {
		t.Fatalf("user request = %+v, %v", user, err)
	}
	select {
	case got := <-done:
		if got.err != nil || got.resp.Text != "meeting done" {
			t.Fatalf("background retry = %+v, %v", got.resp, got.err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("the background retry did not finish")
	}
	if calls != 2 {
		t.Fatalf("%d background calls, want one retry", calls)
	}
}

func TestQueueStopsAfterASecondPreemption(t *testing.T) {
	q := NewQueue()
	calls := make(chan int, 2)
	n := 0
	chat := q.WrapChat(chatFunc(func(ctx context.Context, req llm.Request) (llm.Response, error) {
		if req.Messages[0].Content == "user" {
			return llm.Response{Text: "user"}, nil
		}
		n++
		calls <- n
		<-ctx.Done()
		return llm.Response{}, ctx.Err()
	}))
	done := make(chan error, 1)
	go func() {
		_, err := chat.Chat(Background(context.Background()), queueRequest("meeting"))
		done <- err
	}()
	if got := <-calls; got != 1 {
		t.Fatalf("first background call %d", got)
	}
	if _, err := chat.Chat(context.Background(), queueRequest("user")); err != nil {
		t.Fatal(err)
	}
	if got := <-calls; got != 2 {
		t.Fatalf("second background call %d", got)
	}
	if _, err := chat.Chat(context.Background(), queueRequest("user")); err != nil {
		t.Fatal(err)
	}
	select {
	case err := <-done:
		if !errors.Is(err, ErrPreempted) {
			t.Fatalf("second preemption error = %v", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("the second preemption did not return")
	}
	if n != 2 {
		t.Fatalf("%d calls after a second preemption", n)
	}
}

type queueASR struct {
	transcribe func(context.Context, asr.FileRequest) (asr.Result, error)
}

func (p *queueASR) Caps() asr.Caps { return asr.Caps{File: true, Stream: true} }
func (p *queueASR) Transcribe(ctx context.Context, req asr.FileRequest) (asr.Result, error) {
	return p.transcribe(ctx, req)
}
func (p *queueASR) Open(context.Context, asr.StreamRequest) (asr.Stream, error) {
	return nil, errors.New("not used")
}
func (p *queueASR) Diarize(ctx context.Context, req asr.FileRequest) (asr.Result, error) {
	return p.transcribe(ctx, req)
}
func (p *queueASR) Pieces(asr.PieceTuning) (asr.Pieces, bool) {
	return asr.Pieces{Max: time.Minute}, true
}
func (p *queueASR) VAD() vad.Model { return nil }

func TestQueueDoesNotPreemptASRAndYieldsTheNextSegment(t *testing.T) {
	q := NewQueue()
	started := make(chan int, 2)
	release := make(chan struct{})
	p := q.WrapASR(&queueASR{transcribe: func(ctx context.Context, req asr.FileRequest) (asr.Result, error) {
		started <- len(req.Prompt)
		select {
		case <-release:
			return asr.Result{Text: "done"}, nil
		case <-ctx.Done():
			t.Error("an ASR segment was cancelled by a user arrival")
			return asr.Result{}, ctx.Err()
		}
	}})
	type result struct {
		res asr.Result
		err error
	}
	done := make(chan result, 1)
	go func() {
		res, err := p.(asr.FileTranscriber).Transcribe(Background(context.Background()), asr.FileRequest{Prompt: "one"})
		done <- result{res: res, err: err}
	}()
	if got := <-started; got != 3 {
		t.Fatalf("first segment start %d", got)
	}
	// A user is admitted beside the running background segment. That segment
	// finishes instead of being cancelled.
	userDone := make(chan error, 1)
	go func() {
		_, err := p.(asr.FileTranscriber).Transcribe(context.Background(), asr.FileRequest{Prompt: "u"})
		userDone <- err
	}()
	if got := <-started; got != 1 {
		t.Fatalf("user segment start %d", got)
	}
	close(release)
	if err := <-userDone; err != nil {
		t.Fatal(err)
	}
	select {
	case got := <-done:
		if got.err != nil || got.res.Text != "done" {
			t.Fatalf("background segment = %+v, %v", got.res, got.err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("the background segment did not finish")
	}
}

func TestQueueTimeoutBudgetStartsAfterAdmission(t *testing.T) {
	q := NewQueue()
	userRelease := make(chan struct{})
	started := make(chan struct{})
	chat := q.WrapChat(chatFunc(func(ctx context.Context, req llm.Request) (llm.Response, error) {
		if req.Messages[0].Content == "user" {
			<-userRelease
			return llm.Response{Text: "user"}, nil
		}
		close(started)
		return llm.Response{Text: "meeting"}, nil
	}))
	userDone := make(chan error, 1)
	go func() {
		_, err := chat.Chat(context.Background(), queueRequest("user"))
		userDone <- err
	}()
	// Let the user occupy the queue longer than the background caller's own
	// parent deadline. Queueing must not consume that deadline.
	ctx, cancel := context.WithTimeout(context.Background(), 40*time.Millisecond)
	defer cancel()
	expired := make(chan struct{})
	go func() {
		<-ctx.Done()
		close(expired)
	}()
	type result struct {
		resp llm.Response
		err  error
	}
	done := make(chan result, 1)
	go func() {
		resp, err := chat.Chat(Background(ctx), queueRequest("meeting"))
		done <- result{resp: resp, err: err}
	}()
	<-expired
	close(userRelease)
	if err := <-userDone; err != nil {
		t.Fatal(err)
	}
	got := <-done
	if got.err != nil || got.resp.Text != "meeting" {
		t.Fatalf("background call after queueing = %+v, %v", got.resp, got.err)
	}
	select {
	case <-started:
	default:
		t.Fatal("the background call was never admitted")
	}
}

func TestQueuePreservesASROptionalInterfaces(t *testing.T) {
	q := NewQueue()
	base := &queueASR{}
	wrapped := q.WrapASR(base)
	if got, want := wrapped.Caps(), base.Caps(); got != want {
		t.Errorf("caps = %+v, want %+v", got, want)
	}
	if _, ok := wrapped.(asr.FileTranscriber); !ok {
		t.Error("file transcriber was dropped")
	}
	if _, ok := wrapped.(asr.Streamer); !ok {
		t.Error("streamer was dropped")
	}
	if _, ok := wrapped.(asr.Diarizer); !ok {
		t.Error("diarizer was dropped")
	}
	if pc, ok := wrapped.(asr.PieceCutter); !ok {
		t.Error("piece cutter was dropped")
	} else if policy, ok := pc.Pieces(asr.PieceTuning{}); !ok || policy.Max != time.Minute {
		t.Errorf("piece policy = %+v, %v", policy, ok)
	}
	if va, ok := wrapped.(VoiceActivity); !ok {
		t.Error("voice activity was dropped")
	} else if va.VAD() != nil {
		t.Error("the nil VAD changed")
	}
}
