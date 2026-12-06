package session

import (
	"context"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// TestCleanTuning: a field the user set replaces Voxt's own value; zero
// or below zero keeps Voxt's, so a document without them cleans as before.
func TestCleanTuning(t *testing.T) {
	defaults := cleanTuning{partWords: compose.PieceWords, partsTogether: partsTogether, turnsAfter: earlyCleanAfter,
		liveBlockChars: compose.PieceChars, contextChars: compose.PieceChars, headPauseMS: headHangover, headAsks: headAsks,
		headKeep: headKeep, liveMaxTerms: compose.GlossaryAllUpTo}
	if got := (&run{}).clean(); got != defaults {
		t.Errorf("unset: %+v, want %+v", got, defaults)
	}
	var below settings.Settings
	below.Tuning.Clean = settings.CleanTuning{PartWords: -1, PartsTogether: -1, EarlyCleanAfterSec: -1, LiveBlockChars: -1,
		LiveContextChars: -1, HeadPauseMS: -1, HeadAsks: -1, HeadKeep: -1, LiveMaxTerms: -1}
	if got := (&run{settings: below}).clean(); got != defaults {
		t.Errorf("below zero: %+v, want %+v", got, defaults)
	}
	var set settings.Settings
	set.Tuning.Clean = settings.CleanTuning{PartWords: 120, PartsTogether: 2, EarlyCleanAfterSec: 30, SeparateParts: true, LiveBlockChars: 150,
		LiveContextChars: 80, HeadPauseMS: 900, HeadAsks: 5, HeadKeep: 1, LiveMaxTerms: 60, LiveOnLocalLLM: true, CarrySentence: true}
	want := cleanTuning{partWords: 120, partsTogether: 2, turnsAfter: 30 * time.Second, separateParts: true, carrySentence: true, liveBlockChars: 150,
		contextChars: 80, headPauseMS: 900, headAsks: 5, headKeep: 1, liveMaxTerms: 60, liveOnLocalLLM: true}
	if got := (&run{settings: set}).clean(); got != want {
		t.Errorf("set: %+v, want %+v", got, want)
	}
}

// TestEarlyCleanAfterTuned: with the turns threshold at 30 s, a piece at
// 31 s starts the clean-up, which waits for 45 s by default.
func TestEarlyCleanAfterTuned(t *testing.T) {
	model := &fakeLLM{texts: []string{"<output>\nOne two.\n</output>"}}
	r := newLongHeadRun(t, model)
	r.settings.Tuning.Clean.EarlyCleanAfterSec = 30
	record(r, 31*time.Second)
	r.hearPiece("one two.")
	waitEarly(t, model, 1)
}

// TestSeparateParts: with each piece on its own, a stretch's request is
// its own text alone, not a turn after the stretches before it.
func TestSeparateParts(t *testing.T) {
	model := &fakeLLM{texts: []string{"<output>\nOne two.\n</output>", "<output>\nThree four.\n</output>"}}
	r := newLongHeadRun(t, model)
	r.settings.Tuning.Clean.SeparateParts = true
	record(r, 50*time.Second)
	r.hearPiece("one two.")
	waitEarly(t, model, 1)
	r.hearPiece("one two. three four.")
	waitEarly(t, model, 2)
	if got := model.requests()[1].Messages; !slices.Equal(got, ownMessages(t, r, "three four.")) {
		t.Fatalf("the second stretch sent %+v, want its own request alone", got)
	}
}

// TestCarrySentence: with the switch on, a stretch that ends inside a
// sentence leaves it to the next stretch, and a stretch that is all one
// unfinished sentence waits whole.
func TestCarrySentence(t *testing.T) {
	model := &fakeLLM{texts: []string{"<output>\nOne two.\n</output>", "<output>\nThree four.\n</output>"}}
	r := newLongHeadRun(t, model)
	r.settings.Tuning.Clean.SeparateParts = true
	r.settings.Tuning.Clean.CarrySentence = true
	record(r, 50*time.Second)
	r.hearPiece("one two. three")
	waitEarly(t, model, 1)
	r.hearPiece("one two. three four and")
	r.hearPiece("one two. three four and five.")
	waitEarly(t, model, 2)
	got := model.requests()
	if !slices.Equal(got[0].Messages, ownMessages(t, r, "one two.")) {
		t.Fatalf("the first stretch sent %+v, want its finished sentence", got[0].Messages)
	}
	if !slices.Equal(got[1].Messages, ownMessages(t, r, "three four and five.")) {
		t.Fatalf("the second stretch sent %+v, want the carried sentence with it", got[1].Messages)
	}
}

// TestCarrySentenceOff: with the switch off, a stretch that ends inside a
// sentence is sent as it is.
func TestCarrySentenceOff(t *testing.T) {
	model := &fakeLLM{texts: []string{"<output>\nOne two. Three\n</output>"}}
	r := newLongHeadRun(t, model)
	r.settings.Tuning.Clean.SeparateParts = true
	record(r, 50*time.Second)
	r.hearPiece("one two. three")
	waitEarly(t, model, 1)
	if got := model.requests()[0].Messages; !slices.Equal(got, ownMessages(t, r, "one two. three")) {
		t.Fatalf("the first stretch sent %+v, want it whole", got)
	}
}

// TestPartWordsTuned: the clean-up splits a text into parts of the size
// the user set (compose.PieceWords by default).
func TestPartWordsTuned(t *testing.T) {
	r := newEarlyUnitRun(t, &fakeLLM{}, nil)
	text := strings.Repeat("This is a sentence of eight words here. ", 20) // 160 words
	if parts, err := compose.BuildParts(r.transcribeInput(text)); err != nil || len(parts) != 1 {
		t.Fatalf("default: %d parts, %v", len(parts), err)
	}
	r.settings.Tuning.Clean.PartWords = 50
	if parts, err := compose.BuildParts(r.transcribeInput(text)); err != nil || len(parts) < 3 {
		t.Fatalf("50 words: %d parts, %v", len(parts), err)
	}
}

// TestPieceTuning: the pieces the user set go to the stream as durations;
// below zero is the model's own (zero).
func TestPieceTuning(t *testing.T) {
	got := PieceTuning(settings.ASRTuning{PiecesAfterSec: 30, PieceMinSec: 10, PieceMaxSec: -5, EarlyPiecesAfterSec: 12, EarlyPieceMinSec: 6, EarlyPieceMaxSec: 14, PauseMinMS: 450})
	want := asr.PieceTuning{After: 30 * time.Second, Min: 10 * time.Second, EarlyAfter: 12 * time.Second, EarlyMin: 6 * time.Second, EarlyMax: 14 * time.Second, PauseMin: 450 * time.Millisecond}
	if got != want {
		t.Fatalf("%+v, want %+v", got, want)
	}
}

// TestTimedChatLogsWithoutText: each language model request logs its
// timing and tokens, never its text.
func TestTimedChatLogsWithoutText(t *testing.T) {
	model := &fakeLLM{text: "secret answer"}
	r := newEarlyUnitRun(t, model, nil)
	var mu sync.Mutex
	var logs []string
	r.m.cfg.Log = func(_, message string) {
		mu.Lock()
		logs = append(logs, message)
		mu.Unlock()
	}
	req := llm.Request{Messages: []llm.Message{{Role: llm.User, Content: "secret words"}}, OnDelta: func(string) {}}
	if _, err := r.timedChat(context.Background(), model, req); err != nil {
		t.Fatal(err)
	}
	mu.Lock()
	defer mu.Unlock()
	all := strings.Join(logs, "\n")
	if !strings.Contains(all, "language model request ok: first token ") || !strings.Contains(all, "output tokens") || strings.Contains(all, "secret") {
		t.Fatalf("logs %q", logs)
	}
}
