package main

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"image/color"
	"image/jpeg"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/egoist/mygo/transfer"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/helpertest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// boxServer is a model's service: it answers "Kurz.", or refuses while
// status is set, and keeps the last user message of each request, its
// pictures as their base64.
type boxServer struct {
	mu     sync.Mutex
	status int
	reason string
	blind  bool // the model takes no pictures, in the check as well
	checks int  // requests of llm.Sight with its picture
	sent   [][]string
	hold   chan struct{} // no answer until it is closed
}

func (s *boxServer) set(status int, reason string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.status, s.reason = status, reason
}

func (s *boxServer) requests() [][]string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return slices.Clone(s.sent)
}

func (s *boxServer) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Messages []struct{ Content json.RawMessage }
	}
	err := json.NewDecoder(r.Body).Decode(&body)
	_, _ = io.Copy(io.Discard, r.Body) // else a request withdrawn goes unnoticed
	s.mu.Lock()
	defer s.mu.Unlock()
	if err != nil || len(body.Messages) == 0 {
		s.sent = append(s.sent, []string{fmt.Sprint("not a request: ", err)})
		return
	}
	last := body.Messages[len(body.Messages)-1].Content
	var text string
	var parts []struct {
		Text     string
		ImageURL struct{ URL string } `json:"image_url"`
	}
	var sent []string
	if json.Unmarshal(last, &text) == nil {
		sent = []string{text}
	} else if err := json.Unmarshal(last, &parts); err != nil {
		sent = []string{err.Error()}
	}
	for _, part := range parts {
		sent = append(sent, part.Text+part.ImageURL.URL[strings.Index(part.ImageURL.URL, ",")+1:])
	}
	if strings.HasPrefix(sent[0], "This picture has two halves") {
		s.check(w, sent)
		return
	}
	s.sent = append(s.sent, sent)
	if hold := s.hold; hold != nil {
		s.mu.Unlock()
		select {
		case <-hold:
		case <-r.Context().Done():
		}
		s.mu.Lock()
	}
	if s.status != 0 {
		w.WriteHeader(s.status)
		_ = json.NewEncoder(w).Encode(map[string]any{"error": map[string]string{"message": s.reason}})
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"Kurz.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
}

// check answers llm.Sight: with the picture's colours, unless blind.
func (s *boxServer) check(w http.ResponseWriter, sent []string) {
	answer := "I see no picture"
	if len(sent) > 1 {
		s.checks++
		if s.blind {
			w.WriteHeader(400)
			fmt.Fprint(w, `{"error":{"message":"text only"}}`)
			return
		}
		data, _ := base64.StdEncoding.DecodeString(sent[1])
		picture, err := jpeg.Decode(bytes.NewReader(data))
		if err != nil {
			answer = err.Error()
		} else {
			answer = colorName(picture.At(64, 64)) + " " + colorName(picture.At(192, 64))
		}
	}
	_ = json.NewEncoder(w).Encode(map[string]any{"choices": []any{map[string]any{"message": map[string]string{"content": answer}, "finish_reason": "stop"}}})
}

func colorName(c color.Color) string {
	r, g, b, _ := c.RGBA()
	high := func(v uint32) bool { return v > 0x6000 }
	return map[[3]bool]string{{true, true, true}: "white", {true, true, false}: "yellow", {true, false, false}: "red", {false, true, false}: "green", {false, false, true}: "blue", {}: "black"}[[3]bool{high(r), high(g), high(b)}]
}

// boxServerApp is the app with a server's model.
func boxServerApp(t *testing.T, selection string) (*sessionApp, *fakeTranscriptions, *boxServer) {
	t.Helper()
	server := &boxServer{}
	web := httptest.NewServer(server)
	t.Cleanup(web.Close)
	tr := &fakeTranscriptions{}
	models := &fakeLocal{ASRP: tr, Chat: &llm.Client{Backend: llm.NewOpenAI(llm.Preset{ID: "custom", BaseURL: web.URL + "/v1", DefaultModel: "sees-little"}, "test", nil), Retry: llm.RetryPolicy{MaxAttempts: 1}}}
	a := newSessionApp(t, helpertest.Opt("selection", selection)+","+script(t), func(s *settings.Settings) {
		s.Features.Rewrite.ShowCard, s.Features.Transcribe.Enhance = true, false
	}, models)
	return a, tr, server
}

// E2, E4: a request the service refuses comes back whole, the text in the
// field and the pictures and files in their places, with the service's own
// reason, or that the model takes no pictures. Sent again it is the same.
func TestBoxRefusedSendKeepsTheInput(t *testing.T) {
	for _, tc := range []struct {
		name, reason, want string
		status             int
		blind              bool
		checks             int
	}{
		{"too long", "This model's maximum context length is 65536 tokens, you sent 90210.", "The model cannot take this much (This model's maximum context length is 65536 tokens, you sent 90210). Remove some and send again.", 400, false, 1},
		{"too many pictures", "At most 1 image(s) may be provided in one request.", "The model did not take this: At most 1 image(s) may be provided in one request.", 400, false, 1},
		{"pictures refused in the service's own words", "unknown variant `image_url`, expected `text`", "This model cannot see pictures. Choose another model in Settings.", 400, true, 1},
		{"no pictures", "No endpoints found that support image input", "This model cannot see pictures. Choose another model in Settings.", 404, true, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			stubBoxPDF(t, "report", 2, 12)
			a, tr, server := boxServerApp(t, "")
			front := helpertest.Apps["com.tinyspeck.slackmacgap"]
			startSaying(a, tr, "rewrite/0", front, "")
			tap(a, "rewrite/0", front)
			a.pump("a card that waits for typing", func() bool { return a.box.quiet && a.boxIdle() })
			a.boxAddFiles(boxTestFiles(t, "a.png", "b.pdf"), false)
			a.pump("the files", func() bool { return a.boxPending == 0 && boxAdds(a.app) == "3 [b.pdf]" })
			a.typeNextInCard("sum it up")
			tt := hudTester(a.boxView, boxWinW, boxWinH)
			frames(tt)

			server.set(tc.status, tc.reason)
			server.blind = tc.blind
			for try := range 2 {
				click(t, tt, "Send")
				a.pump("the refusal", func() bool {
					return a.box.err != "" && a.box.shown && a.box.sending == "" && len(server.requests()) == try+1
				})
				frames(tt)
				if a.box.err != tc.want || !hasExact(tt, tc.want) {
					t.Fatalf("says %q, want %q", a.box.err, tc.want)
				}
				if a.box.text != "sum it up" || boxAdds(a.app) != "3 [b.pdf]" || !has(tt, "Preview a.png") || !hasExact(tt, "PDF, 12 pages") || has(tt, "Try again") || !has(tt, "Speak") {
					t.Fatalf("kept %q and %s; texts %q", a.box.text, boxAdds(a.app), tt.Texts())
				}
			}
			if server.checks != 2*tc.checks {
				t.Errorf("%d checks for two refusals, want %d each", server.checks, tc.checks)
			}
			server.set(0, "")
			click(t, tt, "Send")
			a.pump("the answer", func() bool { return a.answer.open && a.answer.text == "Kurz." && !a.sess.State.Live() })
			sent := server.requests()
			if len(sent) != 3 || !slices.Equal(sent[0], sent[1]) || !slices.Equal(sent[0], sent[2]) || strings.Count(strings.Join(sent[0], ""), "sum it up") != 1 {
				t.Errorf("the requests differ, or say it twice: %d, %.300q", len(sent), sent)
			}
			if a.boxTextContent() != "" || len(a.box.images) != 0 {
				t.Errorf("after the answer the card holds %q and %s", a.boxTextContent(), boxAdds(a.app))
			}
		})
	}
}

// A typed follow-up that is refused comes back to the field as well.
func TestBoxRefusedFollowUpKeepsTheText(t *testing.T) {
	a, tr, server := boxServerApp(t, "")
	front := helpertest.Apps["com.tinyspeck.slackmacgap"]
	startSaying(a, tr, "rewrite/0", front, "write a note")
	a.boxSendNow()
	a.pump("the first answer", func() bool { return a.answer.open && !a.sess.State.Live() })
	a.typeNextInCard("shorter")
	server.set(400, "prompt is too long")
	tt := hudTester(a.boxView, boxWinW, boxWinH)
	click(t, tt, "Send")
	a.pump("the refusal", func() bool { return a.box.err != "" && !a.sess.State.Live() })
	if server.checks != 0 {
		t.Errorf("%d checks without a picture", server.checks)
	}
	if a.box.text != "shorter" || a.box.err != "The model cannot take this much (prompt is too long). Remove some and send again." || !a.boxViewState().CanSend {
		t.Fatalf("text %q, error %q", a.box.text, a.box.err)
	}
	server.set(0, "")
	click(t, tt, "Send")
	a.pump("the second answer", func() bool { return len(a.answer.turns) == 2 && !a.sess.State.Live() })
	if last := server.requests()[2]; strings.Count(last[0], "shorter") != 1 || a.boxTextContent() != "" {
		t.Errorf("sent %q, the field holds %q", last, a.boxTextContent())
	}
}

// E5: after a failed send what was said stays in the voice preview, and the
// selection in its place; Try again in the header sends the same.
func TestBoxFailedSendKeepsTheSpeech(t *testing.T) {
	a, tr, server := boxServerApp(t, "the selected text")
	startSaying(a, tr, "rewrite/0", helpertest.Apps["com.tinyspeck.slackmacgap"], "make it formal")
	server.set(500, "down")
	a.boxSendNow()
	a.pump("the failure", func() bool { return a.box.failed && a.box.shown && !a.sess.State.Live() })
	tt := hudTester(a.boxView, boxWinW, boxWinH)
	fitBox(a.app, tt)
	field, said, send := boxFind(t, tt, boxField), boxFind(t, tt, "make it formal"), boxFind(t, tt, "Send")
	retry, title := boxFind(t, tt, "Try again"), boxFind(t, tt, "Rewrite")
	if said.Y < field.Y+field.H || said.Y+said.H > send.Y || !hasExact(tt, "the selected text") || a.box.err == "" || !hasExact(tt, a.box.err) {
		t.Errorf("said %+v, field %+v, Send %+v, error %q, texts %q", said, field, send, a.box.err, tt.Texts())
	}
	if retry.Y > title.Y+title.H || retry.X < title.X+title.W {
		t.Errorf("Try again %+v is not in the header, whose title is %+v", retry, title)
	}
	server.set(0, "")
	before := len(server.requests())
	click(t, tt, "Try again")
	a.pump("the answer", func() bool { return a.answer.open && a.answer.text == "Kurz." && !a.sess.State.Live() })
	if sent := server.requests(); !slices.Equal(sent[0], sent[before]) || a.boxVoiceLive() {
		t.Errorf("sent %q, first %q; the preview still shows %q", sent[before], sent[0], a.boxVoiceLine())
	}
}

// G1: the selection, the clipboard's text, files, typed text, pictures and
// speech reach the model's service in one request, in this order.
func TestBoxSendsEverythingInOneRequest(t *testing.T) {
	stubBoxPDF(t, "page one", 1, 2)
	a, tr, server := boxServerApp(t, "the selected text")
	startSaying(a, tr, "rewrite/0", helpertest.Apps["com.tinyspeck.slackmacgap"], "make it formal")
	tt := hudTester(a.boxView, boxWinW, boxWinH)
	tt.SetClipboardData(transfer.TextData("copied before"))
	frames(tt)
	a.pump("the clipboard and the selection", func() bool {
		return len(a.box.textSegments) == 1 && a.box.selection != "" || a.sess.Selection != "" && len(a.box.textSegments) == 1
	})
	a.typeNextInCard("typed by hand")
	tt.DropFiles(50, 50, boxTestFiles(t, "a.png", "b.pdf", "c.md")...)
	a.pump("the files", func() bool { frames(tt); return a.boxPending == 0 && len(a.box.images) == 2 })
	pictures := slices.Clone(a.box.images)
	click(t, tt, "Send")
	a.pump("the answer", func() bool { return a.answer.open && !a.sess.State.Live() })
	want := []string{
		"<selected_text>\nthe selected text\n</selected_text>\n\n<typed_text>\ncopied before\nFile: b.pdf\npage one\nFile: c.md\ntext of c.md\ntyped by hand\n</typed_text>",
		base64.StdEncoding.EncodeToString(pictures[0]),
		base64.StdEncoding.EncodeToString(pictures[1]),
		"<instruction>\nmake it formal\n</instruction>",
	}
	sent := server.requests()
	if len(sent) != 1 {
		t.Fatalf("%d requests", len(sent))
	}
	for i := range sent[0] {
		sent[0][i] = strings.TrimSpace(sent[0][i])
	}
	if !slices.Equal(sent[0], want) {
		t.Errorf("sent %q\nwant %q", sent[0], want)
	}
}

// A typed instruction sent while a file is still being read waits for it.
func TestBoxSendWaitsForAFile(t *testing.T) {
	a, tr, server := boxServerApp(t, "")
	old := boxReadPDF
	boxReadPDF = func(context.Context, string) (string, [][]byte, int, error) {
		a.boxSendNow()
		return "page one", nil, 1, nil
	}
	t.Cleanup(func() { boxReadPDF = old })
	front := helpertest.Apps["com.tinyspeck.slackmacgap"]
	startSaying(a, tr, "rewrite/0", front, "")
	tap(a, "rewrite/0", front)
	a.pump("a card that waits for typing", func() bool { return a.box.quiet && a.boxIdle() })
	a.typeNextInCard("sum it up")
	a.boxAddFiles([]string{"/tmp/b.pdf"}, false)
	a.pump("the answer", func() bool { return a.answer.open && a.sess.State == session.Done })
	if sent := server.requests(); len(sent) != 1 || !strings.Contains(sent[0][0], "File: b.pdf\npage one\n") || !strings.Contains(sent[0][0], "<instruction>\nsum it up\n") {
		t.Errorf("sent %q", sent)
	}
}
