package local

import (
	"context"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

func TestQueueBackgroundASRWaitsForActiveUser(t *testing.T) {
	q := NewQueue()
	started := make(chan string, 2)
	holdRelease := make(chan struct{})
	p := q.WrapASR(&queueASR{transcribe: func(ctx context.Context, req asr.FileRequest) (asr.Result, error) {
		started <- req.Prompt
		if req.Prompt == "hold" {
			<-holdRelease
		}
		return asr.Result{Text: req.Prompt}, nil
	}})
	userDone := make(chan error, 1)
	go func() {
		_, err := p.(asr.FileTranscriber).Transcribe(context.Background(), asr.FileRequest{Prompt: "hold"})
		userDone <- err
	}()
	if got := <-started; got != "hold" {
		t.Fatalf("user start = %q", got)
	}
	backgroundDone := make(chan error, 1)
	go func() {
		_, err := p.(asr.FileTranscriber).Transcribe(Background(context.Background()), asr.FileRequest{Prompt: "background"})
		backgroundDone <- err
	}()
	select {
	case got := <-started:
		t.Fatalf("background segment started while the user was active: %q", got)
	case <-time.After(50 * time.Millisecond):
	}
	close(holdRelease)
	if err := <-userDone; err != nil {
		t.Fatal(err)
	}
	if got := <-started; got != "background" {
		t.Fatalf("background start after the user = %q", got)
	}
	if err := <-backgroundDone; err != nil {
		t.Fatal(err)
	}
}
