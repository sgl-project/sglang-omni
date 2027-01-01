package voxtcore

import (
	"context"
	"errors"
	"net/http"
	"testing"
	"testing/synctest"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

// Finish returns but the provider leaves Events open until Close.
type stalledStream struct {
	*fakeLiveStream
	writeErr error
	closes   int
}

func (s *stalledStream) Finish() error { return s.writeErr }
func (s *stalledStream) Close()        { s.closes++; s.fakeLiveStream.Close() }

func TestStreamFinishStalled(t *testing.T) {
	writeErr, readErr := errors.New("write failed"), errors.New("provider refused")
	for _, tc := range []struct {
		name              string
		partial           string
		write, read, want error
		wantText          string
		wait              time.Duration
	}{
		{"no final", "", nil, nil, nil, "", asr.FinalTimeout},
		{"salvages partial on timeout", "prefix", nil, nil, nil, "prefix", asr.FinalTimeout},
		{"write failed", "", writeErr, nil, writeErr, "", 500 * time.Millisecond},
		{"reader explains failure", "", writeErr, readErr, readErr, "", 500 * time.Millisecond},
		{"caller cancelled", "prefix", nil, nil, context.Canceled, "", 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				stream := &stalledStream{fakeLiveStream: newFakeLiveStream(), writeErr: tc.write}
				if tc.partial != "" {
					stream.events <- asr.Event{Kind: asr.EventPartial, Text: tc.partial}
				}
				if tc.read != nil {
					stream.events <- asr.Event{Kind: asr.EventError, Err: tc.read}
				}
				var streamCtx context.Context
				calls := Calls{
					newASR: func(StreamStartRequest, *http.Client) (asr.Provider, error) {
						return &fakeStreamer{
							onOpen: func(ctx context.Context, _ asr.StreamRequest) (asr.Stream, error) {
								streamCtx = ctx
								return stream, nil
							},
						}, nil
					},
				}
				started, err := calls.streamStart(t.Context(), StreamStartRequest{Preset: "muse"})
				if err != nil || !started.Streaming {
					t.Fatalf("streamStart: res=%+v err=%v", started, err)
				}
				active := calls.streams[started.StreamID]
				watchdog, stop := context.WithTimeout(t.Context(), asr.FinalTimeout+time.Second)
				defer stop()
				if tc.want == context.Canceled {
					stop()
				}
				start := time.Now()
				result, err := calls.streamFinish(watchdog, StreamFinishRequest{StreamID: started.StreamID})
				elapsed := time.Since(start)
				if tc.wantText != "" {
					if elapsed != tc.wait || err != nil || result.Text != tc.wantText {
						t.Fatalf("after %v: text=%q err=%v, want text %q after %v", elapsed, result.Text, err, tc.wantText, tc.wait)
					}
				} else {
					if elapsed != tc.wait || result.Text != "" || err == nil {
						t.Fatalf("after %v: text=%q err=%v, want error after %v", elapsed, result.Text, err, tc.wait)
					}
					if tc.want != nil {
						if !errors.Is(err, tc.want) {
							t.Fatalf("got %v, want %v", err, tc.want)
						}
					} else {
						var ae *asr.Error
						if !errors.As(err, &ae) || ae.Kind != asr.KindNetwork || ae.Provider != "muse" || !ae.Retryable || errorOf(watchdog, err).Code != CodeSpeech {
							t.Fatalf("expected retryable muse speech error, got %v", err)
						}
					}
				}
				if streamCtx.Err() == nil || stream.closes != 1 || len(calls.streams) != 0 {
					t.Fatalf("stream not released exactly once: closes=%d", stream.closes)
				}
				select {
				case <-active.done:
				default:
					t.Fatal("reader still running")
				}
			})
		})
	}
}
