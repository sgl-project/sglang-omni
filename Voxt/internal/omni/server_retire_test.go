package omni

import (
	"context"
	"errors"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/omni/omnitest"
)

// A model switch while a server is starting retires that server. Its waiter
// must try the replacement instead of surfacing the killed start as a load
// failure.
func TestAcquireRetriesWhenStartIsRetired(t *testing.T) {
	loading := make(chan struct{})
	entered := make(chan struct{})
	var enteredOnce sync.Once
	f := newFake(t, omnitest.Opts{}, func(c *Config) {
		c.BeforeLoad = func(context.Context, string) {
			enteredOnce.Do(func() { close(entered) })
			<-loading
		}
	})
	a := f.asr(t, ASRFast)

	type result struct {
		lease *lease
		err   error
	}
	done := make(chan result, 1)
	go func() {
		l, err := f.rt.acquire(context.Background(), a.spec, a.dir, "")
		done <- result{lease: l, err: err}
	}()

	select {
	case <-entered:
	case <-time.After(10 * time.Second):
		t.Fatal("the server did not start loading")
	}
	f.rt.Unload(ASRFast)
	close(loading)

	select {
	case got := <-done:
		if got.lease != nil {
			got.lease.release()
		}
		if got.err != nil {
			t.Fatalf("a start retired by a model switch failed instead of retrying: %v", got.err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("the retried acquire did not finish")
	}
	eventually(t, "the replacement launch", func() bool { return len(f.records("launch")) == 2 })
	if n := len(f.records("launch")); n != 2 {
		t.Fatalf("%d launches, want the retired start and one replacement", n)
	}
}

// Retirement is the only start error that Runtime.acquire retries. A model
// that really cannot load must still report its failure immediately.
func TestAcquireDoesNotRetryRealStartFailure(t *testing.T) {
	f := newFake(t, omnitest.Opts{Mode: omnitest.ModeFail}, nil)
	a := f.asr(t, ASRFast)
	l, err := f.rt.acquire(context.Background(), a.spec, a.dir, "")
	if l != nil {
		l.release()
	}
	if err == nil || !strings.Contains(err.Error(), "model load failed: fake") {
		t.Fatalf("real start failure = %v, want the model's load error", err)
	}
	if errors.Is(err, errRetired) {
		t.Fatalf("real start failure was misclassified as retirement: %v", err)
	}
	if n := len(f.records("launch")); n != 1 {
		t.Fatalf("%d launches for a real start failure, want 1", n)
	}
}
