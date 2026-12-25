package main

import (
	"context"
	"errors"
	"net"
	"net/http"
	"slices"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/providers"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

var (
	errRefused = &net.OpError{Op: "dial", Net: "tcp", Err: syscall.ECONNREFUSED}
	errNoRoute = &net.OpError{Op: "dial", Net: "tcp", Err: syscall.ETIMEDOUT}
)

// modelAnswers is what the checks of the model come to from now on.
func (b *barApp) modelAnswers(answer func() error) { b.answer.Store(&answer) }

// closedWith waits until the bar closed because of a check, and wants one sentence
// with these words in the notice and in the settings.
func (b *barApp) closedWith(action string, words ...string) {
	b.t.Helper()
	b.phase(sgliveFailed)
	n := b.notice
	if n == nil || n.action != action || n.text != b.sgliveNow().Problem {
		b.t.Fatalf("notice %+v, %+v", n, b.sgliveNow())
	}
	for _, word := range words {
		if !strings.Contains(n.text, word) {
			b.t.Errorf("%q does not say %q", n.text, word)
		}
	}
}

// onlyTold wants a notice with these words, or none without words.
func (b *barApp) onlyTold(action string, words ...string) {
	b.t.Helper()
	n := b.notice
	if len(words) == 0 {
		if n != nil {
			b.t.Errorf("notice %+v", n)
		}
	} else if n == nil || !n.warn || n.action != action || !strings.Contains(n.text, words[0]) {
		b.t.Errorf("notice %+v does not say %q", n, words[0])
	}
}

// checked waits for the log line of a check.
func (b *barApp) checked(what string) {
	b.t.Helper()
	b.pump("the check", func() bool {
		return slices.ContainsFunc(b.logs.Tail(1000, ""), func(e core.LogEntry) bool { return strings.Contains(e.Message, what) })
	})
	b.drain(50 * time.Millisecond)
}

// TestSGLiveModelCannotWork: what stays wrong with the model closes the bar with a
// sentence, and the next try works. What may pass leaves it open.
func TestSGLiveModelCannotWork(t *testing.T) {
	for name, tc := range map[string]struct {
		err    error
		action string // "": the bar stays
		words  []string
	}{
		"no connection": {&llm.Error{Code: llm.CodeNetwork, Err: errRefused}, actionSGLive, []string{"No connection to", "SGLive cannot use sees-well", "Settings → SGLive"}},
		"key refused":   {&llm.Error{Code: llm.CodeAuth}, actionLanguage, []string{"refused the API key", "Settings → Language models"}},
		"no such model": {&llm.Error{Code: llm.CodeModelNotFound}, actionSGLive, []string{"does not have sees-well", "Settings → SGLive"}},
		"wrong address": {&llm.Error{Code: llm.CodeAddress}, actionLanguage, []string{"Nothing answers at the address", "Settings → Language models"}},
		"broken off":    {&llm.Error{Code: llm.CodeNetwork}, "", nil},
		"slow":          {&llm.Error{Code: llm.CodeTimeout}, "", []string{"sees-well has not answered yet"}},
		"no route":      {&llm.Error{Code: llm.CodeNetwork, Err: errNoRoute}, "", []string{"sees-well has not answered yet"}},
		"rate limited":  {&llm.Error{Code: llm.CodeRateLimited}, "", nil},
		"overloaded":    {&llm.Error{Code: llm.CodeOverloaded}, "", nil},
		"server error":  {&llm.Error{Code: llm.CodeServer}, "", nil},
		"test refused":  {&llm.Error{Code: llm.CodeBadRequest}, "", nil},
	} {
		t.Run(name, func(t *testing.T) {
			b := newBarApp(t, "")
			b.modelAnswers(func() error { return tc.err })
			b.openSGLive(false)
			if tc.action == "" {
				b.phase(sgliveOpen)
				b.checked("picture test")
				if b.sgliveNow().Phase != sgliveOpen || b.checks.Load() != 1 {
					t.Errorf("%+v, %d checks", b.sgliveNow(), b.checks.Load())
				}
				b.onlyTold(actionSGLive, tc.words...)
				return
			}
			b.closedWith(tc.action, tc.words...)
			b.modelAnswers(func() error { return nil })
			b.openSGLive(false)
			b.phase(sgliveOpen)
			b.press() // the microphone needs no check
			b.pump("the microphone", func() bool { return b.sgliveNow().Mic })
			if b.checks.Load() != 2 {
				t.Errorf("%d checks for 2 opens", b.checks.Load())
			}
			b.quit()
			b.noneLeft()
		})
	}
}

// TestSGLiveCheckComesLate: the bar does not wait for the check, and the result for
// a bar that is closed changes nothing, also not the next bar.
func TestSGLiveCheckComesLate(t *testing.T) {
	b := newBarApp(t, "")
	late, ended := make(chan struct{}), make(chan struct{})
	b.modelAnswers(func() error {
		defer close(ended)
		<-late
		return &llm.Error{Code: llm.CodeAuth}
	})
	b.openSGLive(false)
	b.phase(sgliveOpen)
	b.pump("the check", func() bool { return b.checks.Load() == 1 })
	b.closeSGLive()
	b.modelAnswers(func() error { return nil })
	b.openSGLive(false)
	b.phase(sgliveOpen)
	close(late)
	<-ended
	b.drain(50 * time.Millisecond)
	if b.sgliveNow() != (sgliveView{Phase: sgliveOpen}) || b.notice != nil {
		t.Errorf("%+v, notice %+v", b.sgliveNow(), b.notice)
	}
}

// loadingSpeech is a speech model on this Mac that has to load.
type loadingSpeech struct {
	*fakeTranscriptions
	load, hear error
}

func (l loadingSpeech) Load(context.Context) error { return l.load }

func (l loadingSpeech) Transcribe(ctx context.Context, r asr.FileRequest) (asr.Result, error) {
	if l.hear != nil {
		return asr.Result{}, l.hear
	}
	return l.fakeTranscriptions.Transcribe(ctx, r)
}

// TestSGLiveSpeechModelDoesNotLoad: the bar closes and names the speech model.
func TestSGLiveSpeechModelDoesNotLoad(t *testing.T) {
	b := newBarApp(t, "")
	works := b.speech.ASRP
	b.speech.ASRP = loadingSpeech{fakeTranscriptions: b.heard, load: asr.Errorf("omni", asr.KindServer, "a file is missing")}
	b.openSGLive(false)
	b.closedWith(actionModels, "could not be loaded", "Settings → Speech models")
	b.checked("a file is missing")
	b.speech.ASRP = works
	b.openSGLive(false)
	b.phase(sgliveOpen)
}

// TestSGLiveSpeechServiceCannotWork: a service gets the connection test of its
// settings, with its own key.
func TestSGLiveSpeechServiceCannotWork(t *testing.T) {
	for name, tc := range map[string]struct {
		err   error
		words string // "": the bar stays
	}{
		"no connection": {asr.NetError(nil, "openai", errRefused), "No connection to"},
		"key refused":   {asr.HTTPError("openai", http.StatusUnauthorized, "", ""), "refused the API key"},
		"wrong model":   {asr.HTTPError("openai", http.StatusNotFound, "", ""), "is not set up correctly"},
		"broken off":    {asr.NetError(nil, "openai", errors.New("reset")), ""},
		"slow":          {asr.NetError(nil, "openai", context.DeadlineExceeded), ""},
		"rate limited":  {asr.HTTPError("openai", http.StatusTooManyRequests, "", ""), ""},
		"server error":  {asr.HTTPError("openai", http.StatusBadGateway, "", ""), ""},
	} {
		t.Run(name, func(t *testing.T) {
			b := newBarApp(t, "", func(s *settings.Settings) {
				providers.PutSpeech(s, settings.Provider{ID: "openai"})
				s.Features.Transcribe.ASR = "openai"
			})
			b.keys.(*memKeys).m["asr.openai"], b.keyMasks["asr.openai"] = "sk-of-speech", "sk-…"
			b.syncRemote()
			b.allowSGLiveHearing()
			previous := runSpeechTest
			runSpeechTest = func(_ context.Context, p settings.Provider, key string, _ *http.Client) providers.TestResult {
				if p.ID != "openai" || key != "sk-of-speech" {
					t.Errorf("tested %s with %q", p.ID, key)
				}
				return providers.TestResult{Err: tc.err}
			}
			t.Cleanup(func() { runSpeechTest = previous })
			b.openSGLive(false)
			if tc.words != "" {
				b.closedWith(actionModels, tc.words, "OpenAI", "Settings → Speech models")
				return
			}
			b.phase(sgliveOpen)
			b.checked("connection test of remote speech service")
			if b.sgliveNow().Phase != sgliveOpen {
				t.Errorf("%+v", b.sgliveNow())
			}
			if name == "slow" {
				b.onlyTold(actionModels, "has not answered yet")
			} else {
				b.onlyTold(actionModels)
			}
		})
	}
}

// TestSGLiveNothingListens: the real requests to a server that does not run come
// back as no connection.
func TestSGLiveNothingListens(t *testing.T) {
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	address := listener.Addr().String()
	listener.Close()
	model := providers.TestPictures(t.Context(), settings.Provider{ID: "custom", Endpoint: "http://" + address + "/v1", Model: "m"}, "", nil)
	if sgliveModelAction(model.Err) != actionSGLive {
		t.Errorf("the model: %v", model.Err)
	}
	for id, endpoint := range map[string]string{"openai": "http://" + address + "/v1", "aliyun": "ws://" + address} {
		if speech := providers.TestSpeech(t.Context(), settings.Provider{ID: id, Endpoint: endpoint}, "sk-any-key", nil); !notConnected(speech.Err) {
			t.Errorf("%s: %v", id, speech.Err)
		}
	}
}

// TestSGLiveSpeechFailsLater: the first utterance that is not recognized gets a
// notice with the way to the settings, the next ones of this bar none.
func TestSGLiveSpeechFailsLater(t *testing.T) {
	b := newBarApp(t, "")
	b.speech.ASRP = loadingSpeech{fakeTranscriptions: b.heard, hear: asr.Errorf("omni", asr.KindServer, "it crashed")}
	b.openSGLive(false)
	b.phase(sgliveOpen)
	_, address, _ := strings.Cut(b.run(1).Input, `"asr_base_url":"`)
	address, _, _ = strings.Cut(address, `"`)
	if status, _ := b.hear(address); status == http.StatusOK {
		t.Fatal("it was recognized")
	}
	b.pump("the notice", func() bool { return b.notice != nil })
	if n := b.notice; n.action != actionModels || !strings.Contains(n.text, "Speech recognition failed") || b.sgliveNow().Phase != sgliveOpen {
		t.Errorf("notice %+v, %+v", n, b.sgliveNow())
	}
	b.closeNotice()
	b.hear(address)
	b.drain(50 * time.Millisecond)
	if b.notice != nil {
		t.Errorf("a second notice %+v", b.notice)
	}
}
