package voxtcore

import (
	"context"
	"path/filepath"
	"slices"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/datadir"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/snippet"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
)

// A Mac library whose Transcribe uses a remote language model and a local
// speech model: the iPhone gets the language model, its clean-up and
// prompts, the enabled terms and the snippets, and learns the speech
// model stayed behind.
func TestLibraryReadFromMac(t *testing.T) {
	ctx := context.Background()
	mac := t.TempDir()
	st, err := sqlitestore.Open(ctx, mac)
	if err != nil {
		t.Fatal(err)
	}
	set, _ := settings.Open(ctx, st.Documents(), nil)
	set.Update(ctx, func(s *settings.Settings) {
		s.General.MainLanguage = "zh"
		s.Providers.LLM = []settings.Provider{{ID: "openai", Model: "gpt-5"}, {ID: "deepseek", Endpoint: "https://api.deepseek.com/v1", Model: "deepseek-chat"}}
		s.Features.Transcribe.LLM, s.Features.Transcribe.ASR = "deepseek", "qwen3-asr-1.7b"
		s.Features.Transcribe.Enhance, s.Features.Transcribe.Cleanup, s.Features.Transcribe.Prompt = true, true, "no emoji"
		s.Features.Translate.Target = "ja"
	})
	st.Dictionary().Put(ctx, store.Term{ID: "a", Term: "SGLang", Enabled: true})
	st.Dictionary().Put(ctx, store.Term{ID: "b", Term: "Off", Enabled: false})
	st.Close()
	file := filepath.Join(t.TempDir(), "mac.voxtlibrary")
	if err := datadir.ExportLibrary(ctx, mac, file); err != nil {
		t.Fatal(err)
	}

	r := call[Library](t, &Calls{}, "", MethodLibraryRead, LibraryPath{Path: file})
	if r.Error != nil {
		t.Fatal(r.Error)
	}
	l := r.Result
	if l.LanguageModel == nil || l.LanguageModel.Preset != "deepseek" || l.LanguageModel.Model != "deepseek-chat" || l.LanguageModel.BaseURL != "https://api.deepseek.com/v1" {
		t.Fatalf("languageModel = %+v, want Transcribe's deepseek", l.LanguageModel)
	}
	if !l.Transcribe.Cleanup || l.Transcribe.Prompt != "no emoji" || l.MainLanguage != "zh" || l.TargetLanguage != "ja" {
		t.Fatalf("library = %+v", l)
	}
	if l.Speech != nil || !slices.Equal(l.Skipped, []string{SkippedLocalASR}) {
		t.Fatalf("speech %+v skipped %v, want the local speech model reported", l.Speech, l.Skipped)
	}
	if len(l.Dictionary.Terms) != 1 || l.Dictionary.Terms[0].Term != "SGLang" {
		t.Fatalf("terms = %+v, want only the enabled one", l.Dictionary.Terms)
	}
}

// The iPhone's export reads back the same through both platforms' code.
func TestLibraryWriteRoundTrip(t *testing.T) {
	file := filepath.Join(t.TempDir(), "phone.voxtlibrary")
	in := Library{
		MainLanguage: "zh", OtherLanguages: []string{"en"},
		Transcribe: Feature{Cleanup: true, Structure: true, Prompt: "p"},
		Translate:  Feature{Cleanup: true}, TargetLanguage: "en",
		LanguageModel: &Provider{Preset: "openai", Model: "gpt-5", Key: "never written"},
		Speech:        &SpeechProvider{Preset: "aliyun", Model: "fun-asr-realtime"},
		Dictionary:    LibraryDict{Enabled: true, Terms: []Term{{Term: "Voxt"}}},
		Snippets:      []Snippet{{Trigger: "mail", Text: "name@example.com"}},
	}
	if r := call[struct{}](t, &Calls{}, "", MethodLibraryWrite, LibraryWrite{Path: file, Library: in}); r.Error != nil {
		t.Fatal(r.Error)
	}
	r := call[Library](t, &Calls{}, "", MethodLibraryRead, LibraryPath{Path: file})
	if r.Error != nil {
		t.Fatal(r.Error)
	}
	out := r.Result
	if out.LanguageModel == nil || out.LanguageModel.Key != "" || out.LanguageModel.Model != "gpt-5" {
		t.Fatalf("languageModel = %+v", out.LanguageModel)
	}
	if out.Speech == nil || out.Speech.Preset != "aliyun" || len(out.Skipped) != 0 {
		t.Fatalf("speech %+v skipped %v", out.Speech, out.Skipped)
	}
	if !out.Transcribe.Cleanup || !out.Transcribe.Structure || out.Transcribe.Prompt != "p" || len(out.Dictionary.Terms) != 1 || len(out.Snippets) != 1 {
		t.Fatalf("library = %+v", out)
	}
	lib, err := datadir.ReadPortable(context.Background(), file)
	if err != nil || lib.Settings.Rewrite.LLM != "openai" {
		t.Fatalf("the Mac reads %v %+v, want every feature on the phone's model", err, lib.Settings.Rewrite)
	}
}

func TestLibraryReadMissingFile(t *testing.T) {
	r := call[Library](t, &Calls{}, "", MethodLibraryRead, LibraryPath{Path: filepath.Join(t.TempDir(), "none.voxtlibrary")})
	if r.Error == nil {
		t.Fatal("read a file that does not exist")
	}
}

// Keys travel only when the file has them, and between the iPhone's
// accounts ("asr.remote" for OpenAI speech) and the Mac's ("asr.openai").
func TestLibraryKeysMapAccounts(t *testing.T) {
	file := filepath.Join(t.TempDir(), "keys.voxtlibrary")
	in := Library{
		LanguageModel: &Provider{Preset: "deepseek"},
		Speech:        &SpeechProvider{Preset: "openai"},
		Keys:          map[string]string{"llm.deepseek": "sk-llm", "asr.remote": "sk-asr", "llm.other": "not set up"},
	}
	if r := call[struct{}](t, &Calls{}, "", MethodLibraryWrite, LibraryWrite{Path: file, Library: in}); r.Error != nil {
		t.Fatal(r.Error)
	}
	lib, err := datadir.ReadPortable(context.Background(), file)
	if err != nil {
		t.Fatal(err)
	}
	if len(lib.Keys) != 2 || lib.Keys["llm.deepseek"] != "sk-llm" || lib.Keys["asr.openai"] != "sk-asr" {
		t.Fatalf("the Mac's keys = %v", lib.Keys)
	}
	r := call[Library](t, &Calls{}, "", MethodLibraryRead, LibraryPath{Path: file})
	if r.Error != nil || r.Result.Keys["llm.deepseek"] != "sk-llm" || r.Result.Keys["asr.remote"] != "sk-asr" {
		t.Fatalf("the iPhone's keys = %v %v", r.Error, r.Result.Keys)
	}
	in.Keys = nil
	if r := call[struct{}](t, &Calls{}, "", MethodLibraryWrite, LibraryWrite{Path: file, Library: in}); r.Error != nil {
		t.Fatal(r.Error)
	}
	if r := call[Library](t, &Calls{}, "", MethodLibraryRead, LibraryPath{Path: file}); r.Result.Keys != nil {
		t.Fatalf("keys without asking: %v", r.Result.Keys)
	}
}

// What the iPhone takes of the Mac's language model setup: never a
// service it cannot use (ChatGPT sign-in), and the model runs whenever
// the Mac's would.
func TestLibraryOfSignInAndEnhance(t *testing.T) {
	lib := func(llms ...string) datadir.PortableLibrary {
		var p settings.Portable
		for _, id := range llms {
			p.LLM = append(p.LLM, settings.Provider{ID: id})
		}
		p.Transcribe.LLM = "codex"
		return datadir.PortableLibrary{Settings: p}
	}
	if l := libraryOf(lib("codex")); l.LanguageModel != nil || !slices.Contains(l.Skipped, SkippedSignInLLM) {
		t.Fatalf("only ChatGPT: %+v skipped %v", l.LanguageModel, l.Skipped)
	}
	if l := libraryOf(lib("codex", "deepseek")); l.LanguageModel == nil || l.LanguageModel.Preset != "deepseek" {
		t.Fatalf("ChatGPT and DeepSeek: %+v", l.LanguageModel)
	}
	for _, c := range []struct {
		enhance, cleanup, structure bool
		prompt                      string
		want                        bool
	}{
		{true, false, true, "", true},   // structure only
		{true, false, false, "x", true}, // a prompt only
		{true, false, false, "", false}, // nothing for the model to do
		{false, true, true, "x", false}, // Enhance off
	} {
		l := lib()
		l.Settings.Transcribe.Enhance, l.Settings.Transcribe.Cleanup, l.Settings.Transcribe.Structure, l.Settings.Transcribe.Prompt = c.enhance, c.cleanup, c.structure, c.prompt
		if got := libraryOf(l).Transcribe.Cleanup; got != c.want {
			t.Errorf("%+v: cleanup %v", c, got)
		}
	}
}

// A file snippet that is one of this iPhone's triggers to dictation takes
// its spelling, so the iPhone updates it in place of adding a second.
func TestReadLibraryMatchesTriggersAsDictationDoes(t *testing.T) {
	ctx := context.Background()
	file := filepath.Join(t.TempDir(), "s.voxtlibrary")
	if err := WriteLibrary(ctx, file, Library{Snippets: []Snippet{{Trigger: "My Email!", Text: "new@b.c"}, {Trigger: "other", Text: "x"}}}); err != nil {
		t.Fatal(err)
	}
	r := call[Library](t, &Calls{}, "", MethodLibraryRead, LibraryPath{Path: file, Snippets: []Snippet{{Trigger: "my email", Text: "old@b.c"}}})
	if r.Error != nil {
		t.Fatal(r.Error)
	}
	if s := r.Result.Snippets; len(s) != 2 || s[0].Trigger != "my email" || s[0].Text != "new@b.c" || s[1].Trigger != "other" {
		t.Fatalf("snippets = %+v", s)
	}
}

// Two snippets of one file that are one trigger to dictation come as one,
// the later's text: the iPhone would otherwise keep both and answer with
// the first.
func TestLibraryOfMergesTriggersInTheFile(t *testing.T) {
	l := libraryOf(datadir.PortableLibrary{Snippets: []snippet.Snippet{{Trigger: "my email", Text: "old"}, {Trigger: "My Email!", Text: "new"}, {Trigger: "other", Text: "x"}}})
	if len(l.Snippets) != 2 || l.Snippets[0] != (Snippet{Trigger: "my email", Text: "new"}) || l.Snippets[1].Trigger != "other" {
		t.Fatalf("snippets = %+v", l.Snippets)
	}
}
