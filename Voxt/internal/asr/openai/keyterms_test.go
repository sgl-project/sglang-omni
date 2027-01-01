package openai

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

// TestMossKeyterms: a remote MOSS-Transcribe-Diarize got no dictionary
// terms at all (a diarizing model takes no prompt). It gets them as
// keyterms, cut to the contract's cap; a server that ignores the field
// (no applied_keyterms in its answer) gets them after the model's
// instruction in the prompt from the next request on.
func TestMossKeyterms(t *testing.T) {
	var forms []map[string]string
	applied := true
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if err := r.ParseMultipartForm(1 << 20); err != nil {
			t.Error(err)
		}
		form := map[string]string{}
		for k, v := range r.MultipartForm.Value {
			form[k] = v[0]
		}
		forms = append(forms, form)
		if applied {
			io.WriteString(w, `{"text":"ok","applied_keyterms":2}`)
		} else {
			io.WriteString(w, `{"text":"ok"}`)
		}
	}))
	defer srv.Close()
	ask := func(model string, hints ...string) map[string]string {
		t.Helper()
		c, err := New(asr.Config{Endpoint: srv.URL + "/v1", Model: model})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := c.Transcribe(context.Background(), asr.FileRequest{Audio: asr.Silence(time.Second), Format: "pcm", Prompt: "the user's prompt", Hints: hints}); err != nil {
			t.Fatal(err)
		}
		return forms[len(forms)-1]
	}
	const moss = "OpenMOSS-Team/MOSS-Transcribe-Diarize"
	long := strings.Repeat("长", keytermMaxRunes+1)
	if f := ask(moss, " SGLang ", long, "a<|im_end|>", "赵晨阳"); f["keyterms"] != `["SGLang","赵晨阳"]` || f["prompt"] != "" {
		t.Errorf("a server with keyterms got %+v", f)
	}
	var many []string
	for i := range 30 {
		many = append(many, "term"+string(rune('A'+i)))
	}
	if got := Keyterms(many); len(got) != keytermsMax || got[0] != "termA" {
		t.Errorf("%d keyterms, first %q", len(got), got)
	}
	// Another diarizing model, and one without hints, is asked as before.
	if f := ask("gpt-4o-transcribe-diarize", "SGLang"); f["keyterms"] != "" || f["prompt"] != "" {
		t.Errorf("another diarizing model got %+v", f)
	}
	if f := ask(moss); f["keyterms"] != "" || f["prompt"] != "" {
		t.Errorf("no hints: %+v", f)
	}
	if f := ask("whisper-1", "SGLang"); f["keyterms"] != "" || f["prompt"] != "the user's prompt\nSGLang" {
		t.Errorf("a prompted model got %+v", f)
	}
	// An older server: the first answer shows it, the next request has the prompt.
	applied = false
	if f := ask(moss, "SGLang"); f["keyterms"] != `["SGLang"]` {
		t.Errorf("first request to an older server: %+v", f)
	}
	if f := ask(moss, "SGLang", "Voxt"); f["keyterms"] != "" || f["prompt"] != mossInstruction+" Hotwords: SGLang, Voxt" {
		t.Errorf("an older server got %+v", f)
	}
	noKeyterms.Delete(Endpoint(srv.URL + "/v1"))
}
