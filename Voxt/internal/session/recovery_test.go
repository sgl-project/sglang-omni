package session

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestASRLimit: recognition after Stop gets a floor plus a share of the
// recording, so a long recording recognised slowly is not cut (the
// user's 4m51s that failed at 30 s).
func TestASRLimit(t *testing.T) {
	cfg := New(Config{}).cfg
	for _, c := range []struct{ audio, want time.Duration }{
		{5 * time.Second, 65 * time.Second},
		{291 * time.Second, 351 * time.Second},
		{10 * time.Minute, 660 * time.Second},
	} {
		if got := cfg.asrLimit(c.audio); got != c.want {
			t.Errorf("limit for %v: %v, want %v", c.audio, got, c.want)
		}
	}
}

// TestASRFallback: a Final that fails or takes too long while the live
// session had text: that text goes on (clean-up, insert), the notice says
// so, and the entry keeps the recording for a retry.
func TestASRFallback(t *testing.T) {
	for _, tc := range []struct {
		name  string
		prov  *fakeStreamer
		limit bool // the session's limit ends it
		raw   string
		kind  asr.Kind
	}{
		{"the Final fails", &fakeStreamer{finalErr: &asr.Error{Kind: asr.KindServer, Detail: "the local speech model stopped answering"}}, false, "partial", asr.KindServer},
		{"the Final takes too long", &fakeStreamer{hang: true}, true, "partial", asr.KindTimeout},
		{"the stream salvages its pieces", &fakeStreamer{salvage: "pieces so far, including the tail", salvageRequiresOpen: true, finalErr: &asr.Error{Kind: asr.KindServer}}, false, "pieces so far, including the tail", asr.KindServer},
	} {
		t.Run(tc.name, func(t *testing.T) {
			model := &fakeLLM{text: "Cleaned."}
			h := newHarness(t, tc.prov, model, nil)
			if tc.limit {
				h.m.cfg.ASRTimeout, h.m.cfg.ASRPerSecond = 100*time.Millisecond, time.Nanosecond
			}
			id := h.start()
			current := sessionRun(t, h)
			h.speak(id, 5)
			end := h.rec.wait(t)
			if end.State != Done || end.Raw != tc.raw || end.Result != "Cleaned." || !end.Inserted || !end.Recording {
				t.Fatalf("end %+v", end)
			}
			if p := end.Problem; p == nil || p.Code != ProblemASR || !p.Degraded || asr.KindOf(p.Err) != tc.kind {
				t.Fatalf("problem %+v", end.Problem)
			}
			if p := h.text.pastes(); !slices.Equal(p, []string{"Cleaned."}) {
				t.Errorf("pasted %q", p)
			}
			requests := model.requests()
			if len(requests) != 1 {
				t.Errorf("%d clean-ups", len(requests))
			}
			if tc.prov.salvageRequiresOpen {
				tc.prov.mu.Lock()
				stream := tc.prov.streams[0]
				tc.prov.mu.Unlock()
				stream.mu.Lock()
				calls := append([]string(nil), stream.lifecycle...)
				closed := stream.closed
				stream.mu.Unlock()
				if !slices.Equal(calls, []string{"salvage", "close"}) || !closed || current.streamReaderDone != nil {
					t.Fatalf("stream calls %q closed=%v reader=%v", calls, closed, current.streamReaderDone)
				}
				if len(requests) == 1 && !containsText(requests[0], tc.raw) {
					t.Fatalf("cleanup request omitted salvaged tail %q", tc.raw)
				}
			}
			es := h.hist.all()
			if len(es) != 1 || es[0].Status != store.StatusDone || es[0].Error == "" || es[0].RawText != tc.raw || es[0].Audio != id+".wav" {
				t.Fatalf("entries %+v", es)
			}
			if until := time.Until(es[0].AudioUntil); until < 6*24*time.Hour || until > 7*24*time.Hour {
				t.Errorf("kept until %v", es[0].AudioUntil)
			}
			if !writeFileForTest(t, h.hist.dir, id+".wav") {
				t.Error("no recording on disk")
			}
		})
	}
}

// TestStreamOpenFailsWhileRecording: the speech model's stream fails to
// open while the user is still speaking. The session fails, and the entry
// keeps what was recorded, ready to Retry, as when the same error comes
// after Stop. It used to end with nothing kept: the recording was lost.
func TestStreamOpenFailsWhileRecording(t *testing.T) {
	gate := make(chan struct{})
	prov := &fakeStreamer{openGate: gate, openErr: &asr.Error{Kind: asr.KindServer, Detail: "the local speech model stopped answering"}}
	h := newHarness(t, prov, nil, nil)
	h.audio.notifyAt, h.audio.notified = 5, make(chan struct{})
	id := h.start()
	select {
	case <-h.audio.notified: // five frames recorded
	case <-time.After(5 * time.Second):
		t.Fatalf("only %d frames recorded", h.audio.recorded())
	}
	close(gate) // the stream's open fails now, mid-recording
	end := h.rec.wait(t)
	if end.State != Failed || end.Problem == nil || end.Problem.Code != ProblemASR || !end.Recording {
		t.Fatalf("end %s recording=%v problem %+v", end.State, end.Recording, end.Problem)
	}
	es := h.hist.all()
	if len(es) != 1 || es[0].Status != store.StatusFailed || es[0].Audio != id+".wav" || !writeFileForTest(t, h.hist.dir, id+".wav") {
		t.Fatalf("entries %+v", es)
	}
}

// TestRecordingRetention: with the settings keeping no recordings, an
// entry keeps its recording for a while only when recognition failed or
// found nothing; with them keeping recordings, for as long as the entry.
func TestRecordingRetention(t *testing.T) {
	for _, tc := range []struct {
		name      string
		prov      asr.Provider
		keepAudio bool
		kept      bool
		until     bool
	}{
		{"done", &fakeFile{text: "x"}, false, false, false},
		{"done, keeping recordings", &fakeFile{text: "x"}, true, true, false},
		{"failed", &fakeFile{err: &asr.Error{Kind: asr.KindServer}}, false, true, true},
		{"failed, keeping recordings", &fakeFile{err: &asr.Error{Kind: asr.KindServer}}, true, true, false},
		{"nothing recognised", &fakeFile{text: " "}, false, true, true},
		{"the stream fails with no text", &fakeStreamer{silent: true, finalErr: &asr.Error{Kind: asr.KindServer}}, false, true, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			h := newHarness(t, tc.prov, nil, func(_ *Config, s *settings.Settings) { s.Privacy.KeepAudio = tc.keepAudio })
			id := h.start()
			h.speak(id, 5)
			end := h.rec.wait(t)
			es := h.hist.all()
			if len(es) != 1 || (es[0].Audio != "") != tc.kept || end.Recording != tc.kept || (!es[0].AudioUntil.IsZero()) != tc.until {
				t.Fatalf("end recording %v, entries %+v", end.Recording, es)
			}
			if writeFileForTest(t, h.hist.dir, id+".wav") != tc.kept {
				t.Error("the file does not match the entry")
			}
		})
	}
}

// retryHarness is a harness with a failed entry whose recording was kept.
func retryHarness(t *testing.T, prov asr.Provider, model LLM, keepAudio bool) (*harness, store.Entry) {
	h := newHarness(t, prov, model, func(_ *Config, s *settings.Settings) {
		s.Privacy.KeepAudio = keepAudio
		s.Features.Transcribe.Enhance = model != nil
	})
	pcm := make([]byte, asr.SampleRate*2) // a second: the fake models do not listen
	for i := 0; i < len(pcm); i += 2 {
		pcm[i+1] = byte(int8(40 * ((i/64)%2*2 - 1)))
	}
	if err := os.WriteFile(filepath.Join(h.hist.dir, "e1.wav"), asr.WAV(pcm, asr.SampleRate), 0o644); err != nil {
		t.Fatal(err)
	}
	e := store.Entry{ID: "e1", Kind: store.KindTranscribe, Status: store.StatusFailed, Error: "asr : timeout: no result within 30s",
		AppBundle: slack.BundleID, AppName: "Slack", Audio: "e1.wav", AudioUntil: time.Now().Add(time.Hour), AudioMS: 1000, CreatedAt: time.Now().Add(-time.Hour)}
	return h, e
}

// The client has a file method for its other models, but this one only streams.
type retryStreamModel struct {
	*fakeFile
	stream  fakeStreamer
	request asr.StreamRequest
}

func (*retryStreamModel) Caps() asr.Caps {
	return asr.Caps{Stream: true, StreamRetry: true, LanguageHints: true, Hints: true, Prompt: true}
}

func (m *retryStreamModel) Open(ctx context.Context, req asr.StreamRequest) (asr.Stream, error) {
	m.request = req
	return m.stream.Open(ctx, req)
}

func TestRetryStreamRecording(t *testing.T) {
	t.Run("current languages, dictionary and context", func(t *testing.T) {
		m := &retryStreamModel{fakeFile: &fakeFile{}}
		m.stream.final = "hello aura link"
		h, e := retryHarness(t, m, nil, false)
		h.m.cfg.Resolve = func(context.Context, Kind, settings.Settings, bool) (Services, error) {
			return Services{ASR: m, ASRInfo: Model{ID: "openai", Model: "gpt-live-transcribe"}}, nil
		}
		s := h.m.cfg.Settings()
		s.General.MainLanguage, s.General.OtherLanguages = "zh", []string{"en", "yue"}
		s.Dictionary.ASRHints, s.Dictionary.SpeechContext = true, "Project notes"
		s.Providers.ASR = []settings.Provider{{ID: "openai", RecognitionPrompt: "Terms: {{DICTIONARY_TERMS}}"}}
		s.Audio.Clean.Off, s.Audio.VAD.Off = true, true
		h.m.cfg.Settings = func() settings.Settings { return s }

		out, err := h.m.Retry(context.Background(), RetryRequest{Entry: e})
		if err != nil || m.calls != 0 || len(m.stream.streams) != 1 {
			t.Fatalf("retry error %v, file calls %d, streams %d", err, m.calls, len(m.stream.streams))
		}
		st, req := m.stream.streams[0], m.request
		if req.SampleRate != asr.SampleRate || st.bytes != asr.BytesPerSecond || !st.closed || !req.KeepSilence {
			t.Errorf("rate %d, sent %d bytes, closed %v, keep silence %v", req.SampleRate, st.bytes, st.closed, req.KeepSilence)
		}
		if req.Lang != "zh" || !slices.Equal(req.LanguageHints, []string{"en", "yue"}) ||
			!slices.Equal(req.Hints, []string{"VoxtNew"}) || req.Prompt != "Project notes\n\nTerms: VoxtNew" {
			t.Errorf("request %+v", req)
		}
		if out.ID != e.ID || out.Status != store.StatusDone || out.Result != "hello VoxtNew" || out.Audio != "" || len(h.text.pastes()) != 0 {
			t.Errorf("entry %+v, pasted %q", out, h.text.pastes())
		}
	})
	t.Run("failed stream keeps the recording without an upload", func(t *testing.T) {
		m := &retryStreamModel{fakeFile: &fakeFile{}}
		m.stream.finalErr = &asr.Error{Kind: asr.KindQuota}
		h, e := retryHarness(t, m, nil, false)
		out, err := h.m.Retry(context.Background(), RetryRequest{Entry: e})
		if asr.KindOf(err) != asr.KindQuota || m.calls != 0 || out.Status != store.StatusFailed || out.Audio != e.Audio || !writeFileForTest(t, h.hist.dir, e.Audio) {
			t.Fatalf("entry %+v, error %v, file calls %d", out, err, m.calls)
		}
	})
	t.Run("live streaming alone does not allow replay", func(t *testing.T) {
		m := &fakeStreamer{multilingual: true}
		h, e := retryHarness(t, m, nil, false)
		_, err := h.m.Retry(context.Background(), RetryRequest{Entry: e})
		if asr.KindOf(err) != asr.KindConfig || len(m.streams) != 0 {
			t.Fatalf("error %v, streams %d", err, len(m.streams))
		}
	})
}

// TestRetry: Retry makes a failed entry again from its recording, in
// place, without inserting anything; a success drops a recording kept
// only for it when the settings keep none.
func TestRetry(t *testing.T) {
	t.Run("done", func(t *testing.T) {
		model := &fakeLLM{text: "Hello, VoxtNew."}
		h, e := retryHarness(t, &fakeFile{text: "hello aura link"}, model, false)
		var mu sync.Mutex
		var stages []State
		var drafts []string
		out, err := h.m.Retry(context.Background(), RetryRequest{Entry: e, OnStage: func(s State) { mu.Lock(); stages = append(stages, s); mu.Unlock() },
			OnDraft: func(d string) { mu.Lock(); drafts = append(drafts, d); mu.Unlock() }})
		if err != nil {
			t.Fatal(err)
		}
		// The clean-up streams out as it is written (History's details show it).
		if len(drafts) == 0 || drafts[len(drafts)-1] != out.Result {
			t.Errorf("drafts %q", drafts)
		}
		if out.ID != "e1" || out.Status != store.StatusDone || out.Error != "" || out.RawText != "hello aura link" || out.Result != "Hello, VoxtNew." ||
			out.ASRProvider != "doubao" || out.LLMProvider != "deepseek" || out.Audio != "" || !out.AudioUntil.IsZero() || out.CreatedAt != e.CreatedAt {
			t.Fatalf("entry %+v", out)
		}
		if !slices.Equal(stages, []State{Recognizing, Composing}) {
			t.Errorf("stages %v", stages)
		}
		if writeFileForTest(t, h.hist.dir, "e1.wav") {
			t.Error("the recording kept for the retry is still there")
		}
		if es := h.hist.all(); len(es) != 1 || es[0].Result != out.Result {
			t.Errorf("written %+v", es)
		}
		if len(h.text.pastes()) != 0 || h.m.Current().State != Idle {
			t.Errorf("pasted %q, session %s", h.text.pastes(), h.m.Current().State)
		}
		// The clean-up got the text with the dictionary's alias replaced.
		if reqs := model.requests(); len(reqs) != 1 || !containsText(reqs[0], "hello VoxtNew") {
			t.Errorf("requests %+v", reqs)
		}
	})
	t.Run("no speech heard: the model gets the whole recording", func(t *testing.T) {
		file := &fakeFile{text: "hello"}
		h, e := retryHarness(t, file, &fakeLLM{text: "Hello."}, false)
		h.vadModel = &fakeVAD{speaks: func(int) bool { return false }}
		out, err := h.m.Retry(context.Background(), RetryRequest{Entry: e})
		if err != nil || out.Result != "Hello." || file.calls != 1 || out.SentMS == 0 {
			t.Fatalf("entry %+v, %d uploads, %v", out, file.calls, err)
		}
	})
	t.Run("the new answer's title replaces the old one", func(t *testing.T) {
		model := &fakeLLM{text: `{"title": "Polite decline", "content": "Thanks, but no."}`}
		h, e := retryHarness(t, &fakeFile{text: "decline politely"}, model, false)
		e.Kind, e.Title, e.Result = store.KindRewrite, "Old title", "old body"
		out, err := h.m.Retry(context.Background(), RetryRequest{Entry: e})
		if err != nil || out.Result != "Thanks, but no." || out.Title != "Polite decline" {
			t.Fatalf("entry %+v, %v", out, err)
		}
	})
	t.Run("rewrite keeps typed text", func(t *testing.T) {
		for _, tc := range []struct{ name, selected, typed string }{
			{"typed only", "", "a rough draft"},
			{"selected and typed", "the selected text", "and the tickets"},
		} {
			t.Run(tc.name, func(t *testing.T) {
				model := &fakeLLM{text: `{"title":"Short","content":"Short."}`}
				h, e := retryHarness(t, &fakeFile{text: "make it shorter"}, model, false)
				e.Kind, e.SourceText, e.TypedText = store.KindRewrite, tc.selected, tc.typed
				out, err := h.m.Retry(context.Background(), RetryRequest{Entry: e})
				if err != nil || out.TypedText != tc.typed {
					t.Fatalf("entry %+v, %v", out, err)
				}
				reqs := model.requests()
				if len(reqs) != 1 {
					t.Fatalf("%d requests", len(reqs))
				}
				got := reqs[0].Messages[len(reqs[0].Messages)-1].Content
				want := "<selected_text>\n" + tc.selected + "\n</selected_text>\n\n<typed_text>\n" + tc.typed + "\n</typed_text>\n\n<instruction>\nmake it shorter\n</instruction>"
				if tc.selected == "" {
					want = "<selected_text>\n" + tc.typed + "\n</selected_text>\n\n<instruction>\nmake it shorter\n</instruction>"
				}
				if got != want {
					t.Errorf("request:\n%s\nwant:\n%s", got, want)
				}
			})
		}
	})
	t.Run("keeping recordings", func(t *testing.T) {
		h, e := retryHarness(t, &fakeFile{text: "x"}, nil, true)
		out, err := h.m.Retry(context.Background(), RetryRequest{Entry: e})
		if err != nil || out.Audio != "e1.wav" || !out.AudioUntil.IsZero() || out.Result != "x" || !writeFileForTest(t, h.hist.dir, "e1.wav") {
			t.Fatalf("entry %+v, %v", out, err)
		}
	})
	t.Run("fails again", func(t *testing.T) {
		h, e := retryHarness(t, &fakeFile{err: &asr.Error{Kind: asr.KindServer, Detail: "the local speech model stopped answering"}}, nil, false)
		out, err := h.m.Retry(context.Background(), RetryRequest{Entry: e})
		if err == nil || out.Status != store.StatusFailed || out.Error == e.Error || out.Audio != "e1.wav" || !out.AudioUntil.Equal(e.AudioUntil) {
			t.Fatalf("entry %+v, %v", out, err)
		}
		if !writeFileForTest(t, h.hist.dir, "e1.wav") {
			t.Error("the recording went")
		}
	})
	t.Run("the clean-up fails", func(t *testing.T) {
		h, e := retryHarness(t, &fakeFile{text: "x"}, &fakeLLM{err: errors.New("boom")}, false)
		out, err := h.m.Retry(context.Background(), RetryRequest{Entry: e})
		if err != nil || out.Status != store.StatusDone || out.Result != "x" || out.Error == "" || out.Audio != "" {
			t.Fatalf("entry %+v, %v", out, err)
		}
	})
	t.Run("translate falls back", func(t *testing.T) {
		h, e := retryHarness(t, &fakeFile{text: "good morning"}, &fakeLLM{err: errors.New("boom")}, false)
		h.fallback = &fakeLLM{text: "早上好"}
		e.Kind, e.TargetLang = store.KindTranslate, "zh-Hans"
		out, err := h.m.Retry(context.Background(), RetryRequest{Entry: e})
		if err != nil || out.Status != store.StatusDone || out.Result != "早上好" || out.LLMProvider != "ollama" || out.LLMModel != "qwen3" {
			t.Fatalf("entry %+v, %v", out, err)
		}
	})
	t.Run("transcribe falls back", func(t *testing.T) {
		h, e := retryHarness(t, &fakeFile{text: "hello aura link"}, &fakeLLM{err: errors.New("boom")}, false)
		h.fallback = &fakeLLM{text: "Hello, VoxtNew."}
		out, err := h.m.Retry(context.Background(), RetryRequest{Entry: e})
		if err != nil || out.Status != store.StatusDone || out.Result != "Hello, VoxtNew." || out.LLMProvider != "ollama" || out.LLMModel != "qwen3" {
			t.Fatalf("entry %+v, %v", out, err)
		}
	})
	t.Run("no recording", func(t *testing.T) {
		h, e := retryHarness(t, &fakeFile{text: "x"}, nil, false)
		e.Audio = ""
		if _, err := h.m.Retry(context.Background(), RetryRequest{Entry: e}); !errors.Is(err, ErrNoRecording) {
			t.Fatalf("err %v", err)
		}
	})
	t.Run("beside a session", func(t *testing.T) {
		h, e := retryHarness(t, &fakeFile{text: "again"}, &fakeLLM{err: errors.New("primary unavailable")}, false)
		h.fallback = &fakeLLM{text: "Again."}
		id := h.start()
		out, err := h.m.Retry(context.Background(), RetryRequest{Entry: e})
		if err != nil || out.Result != "Again." || out.LLMProvider != "ollama" || out.LLMModel != "qwen3" {
			t.Fatalf("entry %+v, %v", out, err)
		}
		if cur := h.m.Current(); cur.ID != id || cur.State != Recording {
			t.Fatalf("the session changed: %+v", cur)
		}
		h.speak(id, 3)
		if end := h.rec.wait(t); end.State != Done || end.Result != "Again." || end.LLM.ID != "ollama" {
			t.Errorf("session %+v", end)
		}
	})
}

// containsText reports whether a request's last message holds text.
func containsText(req llm.Request, text string) bool {
	return len(req.Messages) > 0 && strings.Contains(req.Messages[len(req.Messages)-1].Content, text)
}

func openFakeSessionStream(t *testing.T, h *harness, provider *fakeStreamer) (*run, *fakeStream, <-chan struct{}) {
	t.Helper()
	signals := observeSessionSignals(h)
	waitInitializationSignal(t, signals.asrOpenDone, "ASR Open")
	waitInitializationSignal(t, signals.firstPCM, "PCM send")
	r := sessionRun(t, h)
	provider.mu.Lock()
	stream := provider.streams[len(provider.streams)-1]
	provider.mu.Unlock()
	if r.streamReaderDone == nil {
		t.Fatal("ASR event reader did not start")
	}
	return r, stream, r.streamReaderDone
}

func TestStreamReaderShutdownOnTimeoutWithAndWithoutSalvage(t *testing.T) {
	for _, tc := range []struct {
		name    string
		salvage string
		want    State
	}{
		{name: "salvaged", salvage: "live transcript with recoverable tail", want: Done},
		{name: "no salvage", want: Failed},
	} {
		t.Run(tc.name, func(t *testing.T) {
			provider := &fakeStreamer{hang: true, salvage: tc.salvage, salvageRequiresOpen: true, silent: tc.salvage == "", closeLeavesEventsOpen: true}
			h := newHarness(t, provider, &fakeLLM{text: "Cleaned transcript."}, func(c *Config, s *settings.Settings) {
				c.ASRTimeout, c.ASRPerSecond = 100*time.Millisecond, time.Nanosecond
				s.Features.Transcribe.Enhance = tc.salvage != ""
			})
			id := h.start()
			_, stream, readerDone := openFakeSessionStream(t, h, provider)
			h.speak(id, 4)
			end := h.rec.wait(t)
			if end.State != tc.want {
				t.Fatalf("end %+v, want %s", end, tc.want)
			}
			select {
			case <-readerDone:
			default:
				t.Fatal("event reader remained blocked on the open Events channel")
			}
			stream.mu.Lock()
			closed := stream.closed
			stream.mu.Unlock()
			if !closed {
				t.Fatal("timed out ASR stream was not closed")
			}
			if tc.salvage != "" && (end.Result != "Cleaned transcript." || len(h.text.pastes()) != 1) {
				t.Fatalf("salvaged result %+v deliveries=%q", end, h.text.pastes())
			}
			if tc.salvage != "" && end.Raw != tc.salvage {
				t.Fatalf("raw transcript %q, want %q", end.Raw, tc.salvage)
			}
			if tc.salvage == "" && len(h.text.pastes()) != 0 {
				t.Fatalf("failed ASR unexpectedly delivered %q", h.text.pastes())
			}
			stream.mu.Lock()
			calls := append([]string(nil), stream.lifecycle...)
			stream.mu.Unlock()
			if !slices.Equal(calls, []string{"salvage", "close"}) {
				t.Fatalf("stream calls %q, want salvage before close", calls)
			}
		})
	}
}

func TestStreamReaderShutdownOnCancellationIgnoresLateEvents(t *testing.T) {
	provider := &fakeStreamer{hang: true, closeLeavesEventsOpen: true}
	h := newHarness(t, provider, &fakeLLM{text: "unused"}, func(_ *Config, s *settings.Settings) {
		s.Features.Transcribe.Enhance = false
	})
	id := h.start()
	r, stream, readerDone := openFakeSessionStream(t, h, provider)
	h.m.Cancel(id)
	end := h.rec.wait(t)
	if end.State != Cancelled {
		t.Fatalf("end %+v, want cancelled", end)
	}
	select {
	case <-readerDone:
	default:
		t.Fatal("cancelled event reader remained blocked on the open Events channel")
	}
	before := h.m.Current()
	stream.events <- asr.Event{Kind: asr.EventPartial, Text: "stale partial"}
	stream.events <- asr.Event{Kind: asr.EventPiece, Text: "stale stable text"}
	if after := h.m.Current(); after.Rev != before.Rev || after.Partial != before.Partial || after.Draft != before.Draft {
		t.Fatalf("late events mutated the cancelled snapshot: before %+v, after %+v", before, after)
	}
	if len(h.text.pastes()) != 0 || r.streamReaderDone != nil {
		t.Fatalf("cancellation delivered text or retained reader ownership: deliveries=%q done=%v", h.text.pastes(), r.streamReaderDone)
	}
}

func TestStreamReaderShutdownClosesBeforeJoiningReader(t *testing.T) {
	provider := &fakeStreamer{closeLeavesEventsOpen: true}
	opened, err := provider.Open(context.Background(), asr.StreamRequest{})
	if err != nil {
		t.Fatal(err)
	}
	stream := &closeSignalStream{Stream: opened, closed: make(chan struct{})}
	readerDone := make(chan struct{})
	r := &run{streamReaderDone: readerDone, stream: stream}
	joined := make(chan bool, 1)
	go func() { joined <- r.stopStreamReader(stream) }()

	waitInitializationSignal(t, stream.closed, "stream Close before reader join")
	select {
	case ok := <-joined:
		t.Fatalf("reader shutdown returned %v before the reader exited", ok)
	default:
	}
	close(readerDone)
	select {
	case ok := <-joined:
		if !ok || r.streamReaderDone != nil || r.stream != nil {
			t.Fatalf("reader shutdown ok=%v, remaining reader=%v stream=%v", ok, r.streamReaderDone, r.stream)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("reader shutdown did not finish after the reader exited")
	}
}
