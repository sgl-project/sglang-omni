package voxtcore

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
)

// longSpeech is long enough for compose to split it into parts.
var longSpeech = strings.Repeat("um so the quarterly numbers look fine and we can ship on friday. ", 60)

// A local answer goes through the same steps as a remote one with the
// local rules: the same parts are asked, and the same answers give the
// same result.
func TestLocalPrepareFinalizeMatchesProcess(t *testing.T) {
	req := ProcessRequest{Task: "transcribe", Text: longSpeech, MainLanguage: "en",
		Feature: Feature{Cleanup: true, Prompt: "Keep it short."}, Terms: []Term{{Term: "Voxt", Aliases: []string{"vox"}}}}
	prep, err := Prepare(context.Background(), req)
	if err != nil || prep.Result != nil || len(prep.Parts) < 2 {
		t.Fatalf("prepare: %d parts, result %v, err %v; want several parts", len(prep.Parts), prep.Result, err)
	}
	f := &fakeChat{t: t}
	answers := make([]LocalAnswer, len(prep.Parts))
	for i, part := range prep.Parts {
		_ = part
		text := "<output>Part " + string(rune('A'+i)) + ".</output>"
		answers[i] = LocalAnswer{Text: text, FinishReason: llm.FinishStop, PromptTokens: 10, CompletionTokens: 3}
		f.answers = append(f.answers, fakeAnswer{text: text})
	}
	backend, err := openLLM(startChat(t, f), nil)
	if err != nil {
		t.Fatal(err)
	}
	want, err := transcribe(context.Background(), backend, nil, req, true)
	if err != nil {
		t.Fatal(err)
	}
	calls := f.calls()
	if len(calls) != len(prep.Parts) {
		t.Fatalf("remote asked %d parts, prepare %d", len(calls), len(prep.Parts))
	}
	for i, c := range calls {
		if c.system() != prep.Parts[i][0].Content || c.user() != prep.Parts[i][len(prep.Parts[i])-1].Content {
			t.Fatalf("part %d differs from what process sends", i+1)
		}
	}
	got, err := Finalize(context.Background(), FinalizeRequest{Request: req, Digest: prep.Digest, Answers: answers})
	if err != nil {
		t.Fatal(err)
	}
	got.LatencyMillis, want.LatencyMillis = 0, 0
	if got != want {
		t.Fatalf("finalize = %+v\nprocess  = %+v", got, want)
	}
}

// Requests that need no model come back whole from prepare.
func TestLocalPrepareWithoutModel(t *testing.T) {
	list := []Snippet{{Trigger: "my email address", Text: "me@example.com"}}
	for _, req := range []ProcessRequest{
		{Task: "transcribe", Text: "My email address.", MainLanguage: "en", Feature: Feature{Cleanup: true}, Snippets: list},
		{Task: "transcribe", Text: "send it to my email address", MainLanguage: "en", Snippets: list},
	} {
		prep, err := Prepare(context.Background(), req)
		if err != nil || prep.Result == nil || len(prep.Parts) != 0 || !strings.Contains(prep.Result.Text, "me@example.com") {
			t.Fatalf("prepare(%q) = %+v, %v", req.Text, prep, err)
		}
	}
	if _, err := Prepare(context.Background(), ProcessRequest{Task: "translate", Text: "hi", TargetLanguage: "fr"}); err == nil {
		t.Fatal("translate prepared locally")
	}
}

// Answers for other parts are refused; a failed or cut part is kept as
// recognised, as process keeps a remote failure.
func TestLocalFinalizeChecksAndDegrades(t *testing.T) {
	req := ProcessRequest{Task: "transcribe", Text: "hello there", MainLanguage: "en", Feature: Feature{Cleanup: true}}
	prep, err := Prepare(context.Background(), req)
	if err != nil || len(prep.Parts) != 1 {
		t.Fatalf("prepare: %+v %v", prep, err)
	}
	ok := []LocalAnswer{{Text: "<output>Hello there.</output>", FinishReason: llm.FinishStop}}
	changed := req
	changed.Feature.Prompt = "Answer in French."
	var ce *Error
	if _, err := Finalize(context.Background(), FinalizeRequest{Request: changed, Digest: prep.Digest, Answers: ok}); !errors.As(err, &ce) || ce.Code != CodeParams {
		t.Fatalf("changed settings: err %v, want a params error", err)
	}
	if _, err := Finalize(context.Background(), FinalizeRequest{Request: req, Digest: prep.Digest}); err == nil {
		t.Fatal("finalize without answers succeeded")
	}
	res, err := Finalize(context.Background(), FinalizeRequest{Request: req, Digest: prep.Digest, Answers: ok})
	if err != nil || res.Text != "Hello there." || res.Degraded {
		t.Fatalf("ok: %+v %v", res, err)
	}
	for _, bad := range []LocalAnswer{
		{Error: "model failed to load"},
		{Text: "<output>Hello", FinishReason: llm.FinishLength},
		{Text: "", FinishReason: llm.FinishStop},
	} {
		res, err := Finalize(context.Background(), FinalizeRequest{Request: req, Digest: prep.Digest, Answers: []LocalAnswer{bad}})
		if err != nil || res.Text != "hello there" || !res.Degraded {
			t.Fatalf("answer %+v: %+v %v, want the speech kept", bad, res, err)
		}
	}
}

// The local methods never reach the request's provider.
func TestLocalNeverCallsTheProvider(t *testing.T) {
	f, p := serveChat(t, "remote")
	req := ProcessRequest{Task: "transcribe", Text: "hello there", MainLanguage: "en", Feature: Feature{Cleanup: true}, Provider: p}
	var c Calls
	prep := call[PrepareResult](t, &c, "", MethodPrepare, req)
	if prep.Error != nil || len(prep.Result.Parts) != 1 {
		t.Fatalf("prepare reply: %+v", prep)
	}
	fin := call[ProcessResult](t, &c, "", MethodFinalize, FinalizeRequest{Request: req, Digest: prep.Result.Digest,
		Answers: []LocalAnswer{{Text: "<output>Hello there.</output>", FinishReason: llm.FinishStop}}})
	if fin.Error != nil || fin.Result.Text != "Hello there." {
		t.Fatalf("finalize reply: %+v", fin)
	}
	if n := len(f.calls()); n != 0 {
		t.Fatalf("%d requests reached the provider", n)
	}
}

// C2: a part kept as recognised gets the case of the user's terms back,
// and of the acronyms in Chinese speech; English speech keeps its common
// words. A cleaned part gets the same case (F2): the recogniser writes
// "ios的api" and the 4B copies it.
func TestLocalKeptPartRestoresTermCase(t *testing.T) {
	for _, c := range []struct{ text, lang, want, cleaned string }{
		{"先用 post 再 put 到 github 的 api，然后提 pr。", "zh", "先用 post 再 put 到 GitHub 的 API，然后提 PR。", "post GitHub"},
		{"please post it on github", "en", "please post it on GitHub", "post GitHub"},
	} {
		req := ProcessRequest{Task: "transcribe", Text: c.text, MainLanguage: c.lang, Feature: Feature{Cleanup: true}, Terms: []Term{{Term: "GitHub"}}}
		prep, err := Prepare(context.Background(), req)
		if err != nil || len(prep.Parts) != 1 {
			t.Fatalf("prepare: %+v %v", prep, err)
		}
		res, err := Finalize(context.Background(), FinalizeRequest{Request: req, Digest: prep.Digest, Answers: []LocalAnswer{{Error: "refused: question dropped"}}})
		if err != nil || res.Text != c.want || !res.Degraded {
			t.Errorf("%q: %+v %v, want %q", c.text, res, err, c.want)
		}
		res, err = Finalize(context.Background(), FinalizeRequest{Request: req, Digest: prep.Digest, Answers: []LocalAnswer{{Text: "<output>post github</output>", FinishReason: llm.FinishStop}}})
		if err != nil || res.Text != c.cleaned {
			t.Errorf("cleaned %q: %+v %v", c.text, res, err)
		}
	}
}

// F2: a cleaned part that leaves out a term the speaker said (translated,
// respelled or dropped) is kept as recognised; one the speaker took back
// may go, and a kept term gets the dictionary's case.
func TestLocalCleanedPartKeepsTerms(t *testing.T) {
	terms := []Term{{Term: "GitHub"}, {Term: "Kubernetes"}, {Term: "飞书"}, {Term: "PUT"}}
	for _, c := range []struct{ text, answer, want string }{
		{"把代码推到 github 上，嗯，然后部署到 kubernetes。", "把代码推到代码仓库上，然后部署到 Kubernetes。", "把代码推到 GitHub 上，嗯，然后部署到 Kubernetes。"},
		{"用飞书发给他", "用钉钉发给他", "用飞书发给他"},
		{"push it to github and kubernetes", "Push it to GitLab and Kubernetes.", "push it to GitHub and Kubernetes"},
		{"把代码推到 github 上，嗯，然后部署。", "把代码推到 github 上，然后部署。", "把代码推到 GitHub 上，然后部署。"},
		{"用飞书发，不对，用钉钉发给他", "用钉钉发给他", "用钉钉发给他"},
		{"推到 github，不对，推到 gitlab", "推到 gitlab", "推到 gitlab"},
		{"how should I put it, just ship it", "Just ship it.", "Just ship it."},
		{"how should I put it on github", "How should I put it on github?", "How should I put it on GitHub?"},
		{"send a PUT request", "Send a request.", "send a PUT request"},
		{"这个接口先用 put 请求再看结果", "这个接口先用发送请求再看结果", "这个接口先用 PUT 请求再看结果"},
	} {
		req := ProcessRequest{Task: "transcribe", Text: c.text, MainLanguage: "zh", Feature: Feature{Cleanup: true}, Terms: terms}
		prep, err := Prepare(context.Background(), req)
		if err != nil || len(prep.Parts) != 1 {
			t.Fatalf("prepare: %+v %v", prep, err)
		}
		res, err := Finalize(context.Background(), FinalizeRequest{Request: req, Digest: prep.Digest, Answers: []LocalAnswer{{Text: "<output>" + c.answer + "</output>", FinishReason: llm.FinishStop}}})
		if err != nil || res.Text != c.want {
			t.Errorf("%q -> %q: got %+v %v, want %q", c.text, c.answer, res, err, c.want)
		}
	}
}

// Chinese speech gets an HTTP verb in capitals only where it is said as
// one (a request word after it, or 改成 or 换成 before it), and then the
// other bare verbs of its sentence too; the same words as everyday loan
// words keep their case, in a part kept as recognised and in a cleaned one.
func TestLocalHTTPVerbsOnlyInRequestContext(t *testing.T) {
	for _, c := range []struct{ text, want string }{
		{"我没get你的意思", "我没get你的意思"},
		{"这个点我get了", "这个点我get了"},
		{"我get不到这个点", "我get不到这个点"},
		{"他昨天发了一个post讲这件事", "他昨天发了一个post讲这件事"},
		{"把这行delete掉", "把这行delete掉"},
		{"给它打个patch", "给它打个patch"},
		{"这个输入是put进去的", "这个输入是put进去的"},
		{"我get到了，改成get请求。", "我get到了，改成GET请求。"},
		{"没get 到点，用get。", "没get 到点，用get。"},
		{"我们用get请求", "我们用GET请求"},
		{"这里改成GET", "这里改成GET"},
		{"这里改成get吧", "这里改成GET吧"},
		{"先别发，改成post，不是put，可以吗？", "先别发，改成POST，不是PUT，可以吗？"},
		{"改成 patch，不是 post", "改成 PATCH，不是 POST"},
		{"接口用post方法，再用 delete 接口", "接口用POST方法，再用 DELETE 接口"},
		{"不是put，是post请求", "不是PUT，是POST请求"},
		{"不是put，改成post", "不是PUT，改成POST"},
		{"get和post请求都要支持", "GET和POST请求都要支持"},
		{"把这行delete掉，改成post请求", "把这行delete掉，改成POST请求"},
		{"我get方法了", "我GET方法了"}, // 方法 after the verb is a request word
		{"改成post。不是put进去的", "改成POST。不是put进去的"},
		{"我没get，然后把接口改成post", "我没get，然后把接口改成POST"}, // capitals stay in the clause
		{"改成post，我还是没get", "改成POST，我还是没get"},
		{"他发了个post，说要把接口改成get", "他发了个post，说要把接口改成GET"},
		{"这个url不对，用ios的键盘提个pr看api", "这个URL不对，用iOS的键盘提个PR看API"},
		{"接口支持get、post、put请求", "接口支持GET、POST、PUT请求"}, // a list takes the capitals of its last item
		{"get，post和put请求都要支持", "GET，POST和PUT请求都要支持"},
		{"这个接口要用get, post请求", "这个接口要用GET, POST请求"},
		{"我没get，post请求也不行", "我没get，POST请求也不行"},     // a comma also ends a clause
		{"这个梗没用get，post请求再说", "这个梗没用get，POST请求再说"}, // 没用 opens no list
		{"先发个post，get请求再试", "先发个post，GET请求再试"},
		{"这个点我还是get，接口用post请求", "这个点我还是get，接口用POST请求"}, // 还是 is no contrast
	} {
		req := ProcessRequest{Task: "transcribe", Text: c.text, MainLanguage: "zh", Feature: Feature{Cleanup: true}}
		prep, err := Prepare(context.Background(), req)
		if err != nil || len(prep.Parts) != 1 {
			t.Fatalf("prepare: %+v %v", prep, err)
		}
		for _, a := range []LocalAnswer{{Error: "refused: question dropped"}, {Text: "<output>" + c.text + "</output>", FinishReason: llm.FinishStop}} {
			res, err := Finalize(context.Background(), FinalizeRequest{Request: req, Digest: prep.Digest, Answers: []LocalAnswer{a}})
			if err != nil || res.Text != c.want {
				t.Errorf("%q (%+v): got %q %v, want %q", c.text, a, res.Text, err, c.want)
			}
		}
	}
}

// f2v: an all-capitals term English speech says only in lower case is the
// common word, so a part kept as recognised does not get its case; mixed-case
// terms and Chinese speech keep the dictionary's case.
func TestLocalKeptPartLeavesCommonWords(t *testing.T) {
	terms := []Term{{Term: "PUT"}, {Term: "GitHub"}, {Term: "SDK"}}
	for _, c := range []struct{ text, lang, want string }{
		{"how should I put it on github", "en", "how should I put it on GitHub"},
		{"send a PUT to github", "en", "send a PUT to GitHub"},
		{"这个 sdk 先别发到 github 上。", "zh", "这个 SDK 先别发到 GitHub 上。"},
	} {
		req := ProcessRequest{Task: "transcribe", Text: c.text, MainLanguage: c.lang, Feature: Feature{Cleanup: true}, Terms: terms}
		prep, err := Prepare(context.Background(), req)
		if err != nil || len(prep.Parts) != 1 {
			t.Fatalf("prepare: %+v %v", prep, err)
		}
		res, err := Finalize(context.Background(), FinalizeRequest{Request: req, Digest: prep.Digest, Answers: []LocalAnswer{{Error: "refused: question dropped"}}})
		if err != nil || res.Text != c.want {
			t.Errorf("%q: %+v %v, want %q", c.text, res, err, c.want)
		}
	}
}

// English speech under a Chinese main language gets the English rules (the 4B translated it under the Chinese ones);
// Chinese speech, with or without English words, keeps the Chinese rules.
func TestLocalRulesFollowTheSpeechLanguage(t *testing.T) {
	for _, c := range []struct {
		text, lang string
		english    bool
	}{
		{"Wait, not the new folder. The current folder. Send it by five.", "zh", true},
		{"把文件放到当前文件夹，五点前发出去。", "zh", false},
		{"先用 post 再 put 到 github 的 api。", "zh", false},
		{"把文件放到当前文件夹，五点前发出去。", "en", false},
		{"Send it by five.", "en", true},
	} {
		prep, err := Prepare(context.Background(), ProcessRequest{Task: "transcribe", Text: c.text, MainLanguage: c.lang, Feature: Feature{Cleanup: true}})
		if err != nil || len(prep.Parts) != 1 {
			t.Fatalf("prepare: %+v %v", prep, err)
		}
		if got := strings.HasPrefix(prep.Parts[0][0].Content, "You "); got != c.english {
			t.Errorf("%q (%s): English rules %v, want %v", c.text, c.lang, got, c.english)
		}
	}
}

// The local Chinese prompt keeps a hold and a closing request for approval (rule and example); a remote dictation's
// prompt keeps the shared rules.
func TestLocalChineseRulesKeepAHoldAndAClosingQuestion(t *testing.T) {
	req := ProcessRequest{Task: "transcribe", Text: "先别发，改成 POST，不是 PUT，可以吗？", MainLanguage: "zh", Feature: Feature{Cleanup: true}}
	prep, err := Prepare(context.Background(), req)
	if err != nil || len(prep.Parts) != 1 {
		t.Fatalf("prepare: %+v %v", prep, err)
	}
	system := prep.Parts[0][0].Content
	for _, want := range []string{"“先别发、不要动”这类叫停的话不是改口", "可以吗、行吗、好吗”要保留", "一定要发出去。先别发，附件换成 PDF，不是 Word，可以吗？\n</input>", "一定要发出去。先别发，附件换成 PDF，不是 Word，可以吗？\n</output>"} {
		if !strings.Contains(system, want) {
			t.Errorf("local system prompt lacks %q", want)
		}
	}
	if strings.Contains(system, "自动把握分寸") {
		t.Error("local system prompt has the remote models' rules")
	}
	f, provider := serveChat(t, "<output>先别发，改成 POST，不是 PUT，可以吗？</output>")
	req.Provider = provider
	if _, err := Process(context.Background(), req, nil); err != nil {
		t.Fatal(err)
	}
	if calls := f.calls(); len(calls) != 1 || strings.Contains(calls[0].system(), "叫停") || strings.Contains(calls[0].system(), "附件换成") || !strings.Contains(calls[0].system(), "自动把握分寸") {
		t.Errorf("remote system prompt has the local rules: %+v", calls)
	}
}
