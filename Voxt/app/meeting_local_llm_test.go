package main

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/hehehai/actnowkit/sounds"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestLanguageModelIsLocal: whether a meeting's language model is on this
// Mac is asked of the model the meeting opens, also when the setting names
// none (Automatic) or one that is no longer set up (#5279).
func TestLanguageModelIsLocal(t *testing.T) {
	lmstudio := settings.Provider{ID: "lmstudio", Model: "mock-model"} // its preset's address: localhost
	remote := settings.Provider{ID: llm.Custom, Endpoint: "https://llm.example.com/v1", Model: "mock-model"}
	for _, c := range []struct {
		name  string
		setup []settings.Provider
		id    string
		want  bool
	}{
		{"chosen, on this Mac", []settings.Provider{remote, lmstudio}, "lmstudio", true},
		{"chosen, remote", []settings.Provider{remote, lmstudio}, llm.Custom, false},
		{"Automatic, on this Mac", []settings.Provider{lmstudio}, "", true},
		{"Automatic, remote", []settings.Provider{remote}, "", false},
		{"no longer set up, the rest on this Mac", []settings.Provider{lmstudio}, "deepseek", true},
		{"no longer set up, the rest remote", []settings.Provider{remote}, "lmstudio", false},
		{"none set up", nil, "", false},
	} {
		t.Run(c.name, func(t *testing.T) {
			useKeys(t, &memKeys{m: map[string]string{"llm." + llm.Custom: "sk-mock-123"}})
			a := newSessionApp(t, "", func(s *settings.Settings) { s.Providers.LLM = c.setup }, local.NotInstalled{})
			a.pump("the keys", func() bool { return len(a.local.Installed(local.LLM)) == len(c.setup) })
			_, opened, _ := a.local.LLM(context.Background(), c.id)
			if got := a.languageModelIsLocal(c.id); got != c.want {
				t.Errorf("languageModelIsLocal(%q) = %v, want %v: the meeting opens %q", c.id, got, c.want, opened.ID)
			}
		})
	}
}

// pieceASR is a speech model that recognises a recording in pieces while
// it goes on, as Qwen3-ASR does: one line each half second of audio.
type pieceASR struct{ lines []string }

func (pieceASR) Caps() asr.Caps                            { return asr.Caps{Stream: true, File: true} }
func (pieceASR) Pieces(asr.PieceTuning) (asr.Pieces, bool) { return asr.Pieces{Max: time.Minute}, true }
func (pieceASR) Transcribe(context.Context, asr.FileRequest) (asr.Result, error) {
	return asr.Result{}, nil // nothing after the last piece
}
func (p pieceASR) Open(context.Context, asr.StreamRequest) (asr.Stream, error) {
	return &pieceStream{lines: p.lines, events: make(chan asr.Event, 16)}, nil
}

type pieceStream struct {
	lines  []string
	bytes  int
	said   int // lines given
	events chan asr.Event
	once   sync.Once
}

func (s *pieceStream) text() string { return strings.Join(s.lines[:s.said], " ") }

func (s *pieceStream) Send(pcm []byte) error {
	s.bytes += len(pcm)
	if s.said < len(s.lines) && s.bytes >= (s.said+1)*asr.BytesPerSecond/2 {
		s.said++
		s.events <- asr.Event{Kind: asr.EventPiece, Text: s.text(), Result: asr.Result{Duration: time.Duration(s.bytes) * time.Second / asr.BytesPerSecond}}
	}
	return nil
}

func (s *pieceStream) Finish() error {
	s.once.Do(func() {
		s.events <- asr.Event{Kind: asr.EventFinal, Text: s.text()}
		close(s.events)
	})
	return nil
}
func (s *pieceStream) Close()                   { s.once.Do(func() { close(s.events) }) }
func (s *pieceStream) Events() <-chan asr.Event { return s.events }

// TestMeetingAutomaticLocalModelWaits is a whole meeting in the app with
// its language model on Automatic and a server on this Mac the only one
// set up: the model is not asked while the meeting records, and corrects
// its lines in one request after it (#5279). The setting that allows a
// local model to work meanwhile still does.
func TestMeetingAutomaticLocalModelWaits(t *testing.T) {
	lines := []string{"The first line of the meeting.", "The second line of the meeting.", "The third line of the meeting."}
	for _, c := range []struct {
		name    string
		overlap bool
		want    []int // the lines of each correction request
	}{
		{"waits", false, []int{3}},
		{"allowed while it records", true, []int{1, 1, 1}},
	} {
		t.Run(c.name, func(t *testing.T) {
			var mu sync.Mutex
			var asked []int
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var body struct {
					Messages []struct{ Content string }
				}
				if err := json.NewDecoder(r.Body).Decode(&body); err != nil || len(body.Messages) == 0 {
					http.Error(w, "bad request", http.StatusBadRequest)
					return
				}
				var batch []json.RawMessage
				last := body.Messages[len(body.Messages)-1].Content
				if json.Unmarshal([]byte(last), &batch) == nil { // the summary's request is no array
					mu.Lock()
					asked = append(asked, len(batch))
					mu.Unlock()
				}
				w.Header().Set("Content-Type", "application/json")
				_ = json.NewEncoder(w).Encode(map[string]any{"choices": []any{map[string]any{ // the test's own server: a lost answer fails the test
					"message": map[string]any{"role": "assistant", "content": last}, "finish_reason": "stop"}}})
			}))
			defer srv.Close()
			requests := func() []int {
				mu.Lock()
				defer mu.Unlock()
				return slices.Clone(asked)
			}
			s := newSessionApp(t, "", func(st *settings.Settings) {
				st.Features.Meeting.Mode = "recording"
				st.Tuning.Meeting.OverlapOnLocalLLM = c.overlap
				st.Providers.LLM = []settings.Provider{{ID: "lmstudio", Endpoint: srv.URL + "/v1", Model: "mock-model"}}
			}, &fakeLocal{ASRP: pieceASR{lines}})
			useTestSounds(t, s.app)
			s.playSound = func(sounds.Target) {}

			s.startMeeting()
			s.pump("the meeting", func() bool { return s.meetSnap.State == meeting.StateRecording })
			id := s.meetSnap.ID
			s.pump("its audio", func() bool { return s.meetSnap.Elapsed > 2*time.Second })
			if c.overlap {
				s.pump("the corrections while it records", func() bool { return len(requests()) == len(lines) })
			}
			if got := requests(); !c.overlap && len(got) != 0 {
				t.Errorf("%d correction requests while the meeting records, want none", len(got))
			}
			s.meetingFinish()
			s.pump("the correction and the summary", func() bool {
				// The meeting leaves the overlay with the summary already marked
				// as under way; its row says done before that.
				_, working := s.meetMgr.Summarizing(id)
				return !s.meetingActive() && !working
			})
			if rows := meetingRows(t, s); len(rows) != 1 || rows[0].Status != store.MeetingDone {
				t.Fatalf("the meeting's row: %+v", rows)
			}
			if got := requests(); !slices.Equal(got, c.want) {
				t.Errorf("correction requests of %v lines, want %v", got, c.want)
			}
		})
	}
}
