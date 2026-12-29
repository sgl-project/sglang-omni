package voxtcore

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
)

func TestCallScript(t *testing.T) {
	for _, c := range []struct {
		name string
		req  ScriptRequest
		want string
	}{
		{"Traditional", ScriptRequest{Text: "请发报告给王老师。", Script: "zh-Hant", Language: "zh-Hant"}, "請發報告給王老師。"},
		{"Simplified", ScriptRequest{Text: "請發報告給王老師。", Script: "zh-Hans"}, "请发报告给王老师。"},
		{"no script", ScriptRequest{Text: "請发报告"}, "請发报告"},
		{"the dictionary's spelling", ScriptRequest{Text: "请问台积电", Script: "zh-Hant", Terms: []Term{{Term: "台積電"}}}, "請問台積電"},
		{"Japanese by its kana", ScriptRequest{Text: "東京駅で会う", Script: "zh-Hans"}, "東京駅で会う"},
		{"Japanese by its language", ScriptRequest{Text: "東京駅", Script: "zh-Hans", Language: "ja"}, "東京駅"},
	} {
		if r := call[ScriptResult](t, &Calls{}, "", MethodScript, c.req); r.Error != nil || r.Result.Text != c.want {
			t.Errorf("%s: %+v, want %q", c.name, r, c.want)
		}
	}
}

// TestRemoteSpeechScript: a remote service's recording comes back in the
// user's script, whichever one the service wrote.
func TestRemoteSpeechScript(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"text":"请发报告给王老师","language":"zh"}`) // a response writer in a test
	}))
	t.Cleanup(srv.Close)
	path := filepath.Join(t.TempDir(), "take.wav")
	if err := os.WriteFile(path, asr.WAV([]byte{0, 0, 1, 0}, asr.SampleRate), 0o600); err != nil {
		t.Fatal(err)
	}
	for script, want := range map[string]string{"zh-Hant": "請發報告給王老師", "": "请发报告给王老师"} {
		r := call[SpeechResult](t, &Calls{}, "", MethodTranscribe, SpeechRequest{Path: path, Endpoint: srv.URL + "/v1", Model: "whisper-1", Key: "k", Script: script})
		if r.Error != nil || r.Result.Text != want {
			t.Errorf("script %q: %+v, want %q", script, r, want)
		}
	}
}

// scriptStream answers every push with a Simplified partial.
type scriptStream struct{ events chan asr.Event }

func (s scriptStream) Send([]byte) error { return nil }
func (s scriptStream) Finish() error {
	s.events <- asr.Event{Kind: asr.EventFinal, Result: asr.Result{Text: "请发报告给王老师。", Lang: "zh"}}
	close(s.events)
	return nil
}
func (s scriptStream) Close()                   {}
func (s scriptStream) Events() <-chan asr.Event { return s.events }
func (s scriptStream) Salvage() string          { return "" }

// TestStreamScript: live partials and the final are in the user's script.
func TestStreamScript(t *testing.T) {
	live := scriptStream{events: make(chan asr.Event)}
	var calls Calls
	calls.newASR = func(StreamStartRequest, *http.Client) (asr.Provider, error) {
		return &fakeStreamer{onOpen: func(context.Context, asr.StreamRequest) (asr.Stream, error) { return live, nil }}, nil
	}
	started := call[StreamStartResult](t, &calls, "", MethodStreamStart, StreamStartRequest{Preset: "doubao", Language: "zh-Hant", Script: "zh-Hant"})
	if !started.Result.Streaming {
		t.Fatalf("start: %+v", started)
	}
	// The second send is received once the first is in place.
	live.events <- asr.Event{Kind: asr.EventPartial, Text: "请发报", Result: asr.Result{Segments: []asr.SpeakerSegment{{Speaker: "1", Text: "请发报"}}}}
	live.events <- asr.Event{Kind: asr.EventPartial}
	pushed := call[StreamPushResult](t, &calls, "", MethodStreamPush, StreamPushRequest{StreamID: started.Result.StreamID})
	if pushed.Error != nil || pushed.Result.Partial != "請發報" || len(pushed.Result.Segments) != 1 || pushed.Result.Segments[0].Text != "請發報" {
		t.Errorf("partial: %+v", pushed)
	}
	final := call[SpeechResult](t, &calls, "", MethodStreamFinish, StreamFinishRequest{StreamID: started.Result.StreamID})
	if final.Error != nil || final.Result.Text != "請發報告給王老師。" || len(final.Result.Segments) != 1 || final.Result.Segments[0].Text != "請發報" {
		t.Errorf("final: %+v", final)
	}
}

// TestCleanupScript: the prompt names the user's script, and a clean-up in
// the other one, or a part the model failed on, still comes out in it. A
// snippet keeps the text it was saved with.
func TestCleanupScript(t *testing.T) {
	snippets := []Snippet{{Trigger: "我的签名", Text: "王小明，软件部"}}
	for _, c := range []struct{ name, main, text, answer, want, rule string }{
		{"Traditional", "zh-Hant", "嗯請發報告給王老師", "请发报告给王老师。", "請發報告給王老師。", "中文一律寫成繁體中文"},
		{"Simplified", "zh-Hans", "嗯请发报告给王老师", "請發報告給王老師。", "请发报告给王老师。", "中文一律写成简体中文"},
		{"failed", "zh-Hant", "请发报告给王老师", "", "請發報告給王老師", "中文一律寫成繁體中文"},
		{"snippet", "zh-Hant", "请加我的签名", "请加我的签名", "請加王小明，软件部", "中文一律寫成繁體中文"},
	} {
		f, p := serveChat(t, c.answer)
		res, err := Process(context.Background(), ProcessRequest{Task: "transcribe", Text: c.text, MainLanguage: c.main,
			Feature: Feature{Cleanup: true}, Snippets: snippets, Provider: p}, nil)
		if err != nil || res.Text != c.want {
			t.Errorf("%s: %q, %v, want %q", c.name, res.Text, err, c.want)
		}
		if system := f.calls()[0].system(); !strings.Contains(system, c.rule) {
			t.Errorf("%s: the prompt lacks %q:\n%s", c.name, c.rule, system)
		}
	}
	res, err := Process(context.Background(), ProcessRequest{Task: "transcribe", Text: "请发报告", MainLanguage: "zh-Hant"}, nil)
	if err != nil || res.Text != "請發報告" {
		t.Errorf("clean-up off: %q, %v", res.Text, err)
	}
}

// TestTranslationScript: a translation into Chinese is in the target's
// script, else the user's; Japanese keeps its kanji.
func TestTranslationScript(t *testing.T) {
	for _, c := range []struct{ target, main, text, answer, want string }{
		{"zh", "zh-Hant", "Send the report.", "发送报告。", "發送報告。"},
		{"zh-Hans", "en", "Send the report.", "發送報告。", "发送报告。"},
		{"en", "zh-Hant", "Send the report to the teacher.", "把报告发给老师。", "把報告發給老師。"}, // back into the main language
		{"ja", "zh-Hans", "发送报告。", "報告書送付。", "報告書送付。"},
	} {
		_, p := serveChat(t, c.answer)
		res, err := Process(context.Background(), ProcessRequest{Task: "translate", Text: c.text, Typed: true,
			TargetLanguage: c.target, MainLanguage: c.main, Provider: p}, nil)
		if err != nil || res.Text != c.want {
			t.Errorf("%s from %s: %q, %v, want %q", c.target, c.main, res.Text, err, c.want)
		}
	}
}

// TestLocalScript: the 4B's prompt and speech do not change with the script
// (its rules are in Simplified); its answer comes back in the user's.
func TestLocalScript(t *testing.T) {
	request := func(main, text string) ProcessRequest {
		return ProcessRequest{Task: "transcribe", Text: text, MainLanguage: main, Feature: Feature{Cleanup: true}, Terms: []Term{{Term: "台積電"}}}
	}
	prepared := func(req ProcessRequest) PrepareResult {
		t.Helper()
		prep, err := Prepare(t.Context(), req)
		if err != nil || len(prep.Parts) != 1 {
			t.Fatalf("prepare: %+v %v", prep, err)
		}
		return prep
	}
	req := request("zh-Hant", "嗯請把報告發給台積電")
	prep := prepared(req)
	simplified, _ := json.Marshal(prepared(request("zh-Hans", "嗯请把报告发给台积电")).Parts)
	if got, _ := json.Marshal(prep.Parts); string(got) != string(simplified) {
		t.Errorf("the model is asked\n%s\nwant\n%s", got, simplified)
	}
	for _, c := range []struct {
		answer LocalAnswer
		want   string
	}{
		{LocalAnswer{Text: "请把报告发给台积电。", FinishReason: llm.FinishStop}, "請把報告發給台積電。"},
		{LocalAnswer{Error: "refused"}, "嗯請把報告發給台積電"},
	} {
		res, err := Finalize(t.Context(), FinalizeRequest{Request: req, Digest: prep.Digest, Answers: []LocalAnswer{c.answer}})
		if err != nil || res.Text != c.want {
			t.Errorf("%+v: %q, %v, want %q", c.answer, res.Text, err, c.want)
		}
	}
}

// The keyboard cleans up by itself with the prompts written here.
func TestComposePromptsScript(t *testing.T) {
	for main, want := range map[string]string{"zh-Hant": "中文一律寫成繁體中文", "zh-Hans": "中文一律写成简体中文"} {
		got := ComposePrompts(ComposePromptsRequest{MainLanguage: main, TranscribeCleanup: true})
		if !strings.Contains(got.TranscribeZH, want) {
			t.Errorf("%s: the prompt does not say %s:\n%s", main, want, got.TranscribeZH)
		}
	}
	for _, main := range []string{"zh", "en"} {
		if got := ComposePrompts(ComposePromptsRequest{MainLanguage: main, TranscribeCleanup: true}); strings.Contains(got.TranscribeZH, "中文一律写成") {
			t.Errorf("%s: the prompt names a script", main)
		}
	}
}

// TestJapaneseStays: Japanese in kanji alone keeps its characters when the
// service names the language, or the other speaker lines show it.
func TestJapaneseStays(t *testing.T) {
	segments := func(texts ...string) (list []SpeakerSegment) {
		for _, text := range texts {
			list = append(list, SpeakerSegment{Text: text})
		}
		return list
	}
	for _, c := range []struct {
		name, said string
		in, want   []SpeakerSegment
	}{
		{"named", "ja", segments("国会"), segments("国会")},
		{"by the other lines", "", segments("国会", "そうです", "駅前です"), segments("国会", "そうです", "駅前です")},
		{"one Japanese line", "", segments("国会", "请发报告", "そうです"), segments("國會", "請發報告", "そうです")},
	} {
		if got := writeSegments(chineseWriter("zh-Hant", nil), c.in, c.said); !reflect.DeepEqual(got, c.want) {
			t.Errorf("%s: %+v, want %+v", c.name, got, c.want)
		}
	}
	for _, c := range []struct {
		heard []string
		want  string
	}{{nil, ""}, {[]string{"ja", "ja"}, "ja"}, {[]string{"ja", "zh"}, ""}, {[]string{"ja", ""}, ""}} {
		if got := oneLanguage(c.heard); got != c.want {
			t.Errorf("oneLanguage(%q) = %q, want %q", c.heard, got, c.want)
		}
	}
	for said, want := range map[string]string{"Japanese": "国会", "": "國會"} {
		_, p := serveChat(t, "国会")
		res, err := Process(context.Background(), ProcessRequest{Task: "transcribe", Text: "国会", MainLanguage: "zh-Hant", SpokenLanguage: said,
			Feature: Feature{Cleanup: true}, Provider: p}, nil)
		if err != nil || res.Text != want {
			t.Errorf("clean-up of speech in %q: %q, %v, want %q", said, res.Text, err, want)
		}
	}
}

// TestDiarizeJapanese: the language the service reports reaches the lines.
func TestDiarizeJapanese(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"text":"国会","language":"japanese","segments":[{"start":0,"end":2,"speaker":"S01","text":"国会"}]}`))
	}))
	defer srv.Close()
	path := filepath.Join(t.TempDir(), "sample.wav")
	if err := os.WriteFile(path, asr.WAV(make([]byte, 16000*2*2), 16000), 0o600); err != nil {
		t.Fatal(err)
	}
	calls := &Calls{HTTP: srv.Client()}
	res := call[SpeechResult](t, calls, "", MethodDiarize, SpeechRequest{Path: path, Preset: "openai", Endpoint: srv.URL,
		Model: "moss-transcribe-diarize-pro", Key: "k", Script: "zh-Hant"})
	if res.Error != nil || res.Result.Text != "国会" || res.Result.Segments[0].Text != "国会" {
		t.Errorf("%+v", res)
	}
}
