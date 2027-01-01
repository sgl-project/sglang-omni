package session

import (
	"bytes"
	"context"
	"errors"
	"slices"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// TestUtterance: audio of SGLive's microphone becomes text as a dictation does,
// with the dictionary, beside a session, and nobody else sees it.
func TestUtterance(t *testing.T) {
	heard := &fakeFile{text: " open aura link, stop "}
	h := newHarness(t, heard, nil, func(cfg *Config, s *settings.Settings) {
		s.Dictionary.ASRHints, s.Privacy.LogText, s.Features.EndWord = true, true, "stop"
		cfg.ResolveASR = func(context.Context, Kind, settings.Settings) ASRReadiness {
			return ASRReadiness{ASR: heard, ASRInfo: Model{ID: "doubao"}}
		}
	})
	voice := slices.Concat(quietFrame, quietFrame, frame, frame, frame, quietFrame, quietFrame)
	text, err := h.m.Utterance(t.Context(), voice, "doubao", []string{"SGLive"})
	if err != nil || text != "open VoxtNew, stop" {
		t.Fatalf("got %q, %v", text, err)
	}
	if !slices.Equal(heard.hints, []string{"SGLive", "VoxtNew"}) {
		t.Errorf("hints %q", heard.hints)
	}
	if h.hist.all() != nil || len(h.rec.all()) > 0 || h.m.Current().State != Idle {
		t.Errorf("history %+v, snapshots %+v", h.hist.all(), h.rec.all())
	}
	if logs := strings.Join(h.logs, "\n"); strings.Contains(logs, "open") {
		t.Errorf("the log has the words: %s", logs)
	}

	if _, err := h.m.Utterance(t.Context(), voice, "whisper", nil); !errors.Is(err, ErrOtherModel) || heard.calls != 1 {
		t.Errorf("another model: %v, %d requests", err, heard.calls)
	}
}

// TestUtteranceShortStop: SGLive found the speech itself, so a "stop" that the
// voice detection of a dictation takes for noise still reaches the speech model.
func TestUtteranceShortStop(t *testing.T) {
	heard := &fakeFile{text: "stop"}
	deaf := &fakeVAD{speaks: func(int) bool { return false }}
	h := newHarness(t, heard, nil, func(cfg *Config, s *settings.Settings) {
		s.Audio.Clean.Off = true
		cfg.ResolveASR = func(context.Context, Kind, settings.Settings) ASRReadiness {
			return ASRReadiness{ASR: heard, ASRInfo: Model{ID: "doubao"}, VAD: deaf}
		}
	})
	short := slices.Concat(quietFrame, frame, quietFrame)
	if text, err := h.m.Utterance(t.Context(), short, "doubao", nil); err != nil || text != "stop" {
		t.Fatalf("got %q, %v", text, err)
	}
	if !bytes.Equal(heard.audio, short) {
		t.Errorf("the model got %d of %d bytes", len(heard.audio), len(short))
	}
}

// TestUtteranceIsCancelled: SGLive drops a request when the user goes on talking.
func TestUtteranceIsCancelled(t *testing.T) {
	started := make(chan struct{}, 1)
	heard := &fakeFile{transcribeStarted: started, transcribeGate: make(chan struct{})}
	h := newHarness(t, heard, nil, func(cfg *Config, _ *settings.Settings) {
		cfg.ResolveASR = func(context.Context, Kind, settings.Settings) ASRReadiness {
			return ASRReadiness{ASR: heard, ASRInfo: Model{ID: "doubao"}}
		}
	})
	ctx, cancel := context.WithCancel(t.Context())
	go func() { <-started; cancel() }()
	if _, err := h.m.Utterance(ctx, slices.Repeat(frame, 5), "doubao", nil); err == nil {
		t.Error("a cancelled request has a text")
	}
}
