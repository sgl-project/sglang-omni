package main

import (
	"context"
	"errors"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/omni"
)

// TestSmokeOpenedTheModel: --smoke fails when the library opened another
// speech model than the one asked for (the system recognizer, when the
// model asked for is not installed), and says which one it opened.
func TestSmokeOpenedTheModel(t *testing.T) {
	if err := smokeOpenedTheModel("asr.fast", "asr.fast", "/hub"); err != nil {
		t.Errorf("the model asked for: %v", err)
	}
	err := smokeOpenedTheModel("asr.fast", "asr.system", "/hub")
	if err == nil || !strings.Contains(err.Error(), "the library opened asr.system") {
		t.Errorf("another model: %v, want it to name asr.system", err)
	}
}

// Advance a virtual clock through a full cold load and a slow response.
// Even the old four-minute outer timer must not cut a CUDA load short.
func TestSmokeSpeechColdStart(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		queue := make(chan func(), 1)
		processed, progress := false, 0
		queue <- func() { processed = true }
		got, err := waitForSmokeSpeech(queue, func(string, ...any) { progress++ }, func(ctx context.Context) (string, error) {
			select {
			case <-time.After(omni.DefaultStartTimeout + time.Second):
				return "ready", nil
			case <-ctx.Done():
				return "", ctx.Err()
			}
		})
		if err != nil || got != "ready" || !processed || progress == 0 {
			t.Fatalf("cold start: %q, %v, queue=%t, updates=%d", got, err, processed, progress)
		}
	})
}

func TestSmokeSpeechDeadline(t *testing.T) {
	for _, stuck := range []bool{false, true} {
		synctest.Test(t, func(t *testing.T) {
			release := make(chan struct{})
			defer close(release)
			start := time.Now()
			_, err := waitForSmokeSpeech(nil, func(string, ...any) {}, func(ctx context.Context) (string, error) {
				<-ctx.Done()
				if stuck {
					<-release
				}
				return "", ctx.Err()
			})
			want := omni.DefaultStartTimeout + time.Minute
			if stuck {
				want += time.Minute
			}
			if time.Since(start) != want || err == nil || errors.Is(err, context.DeadlineExceeded) == stuck {
				t.Fatalf("stuck=%t: got %v after %v, want a deadline at %v", stuck, err, time.Since(start), want)
			}
		})
	}
}
