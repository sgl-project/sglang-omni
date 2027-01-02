package session

import (
	"context"
	"errors"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestTranslateFallback: when the language model fails, Translate asks
// its fallback model once, which then answers the rest of the session
// (the strict retry too); the snapshot and the entry name the model that
// answered last.
func TestTranslateFallback(t *testing.T) {
	boom := errors.New("503 overloaded")
	for _, tc := range []struct {
		name             string
		main, fallback   *fakeLLM
		state            State
		result, model    string
		mainN, fallbackN int
	}{
		{"the model answers", &fakeLLM{text: "早上好"}, &fakeLLM{text: "早安"}, Done, "早上好", "deepseek", 1, 0},
		{"the model fails", &fakeLLM{err: boom}, &fakeLLM{text: "早安"}, Done, "早安", "ollama", 1, 1},
		{"the fallback is asked again strictly", &fakeLLM{err: boom}, &fakeLLM{texts: []string{"Good morning.", "早安"}}, Done, "早安", "ollama", 1, 2},
		{"both fail", &fakeLLM{err: boom}, &fakeLLM{err: boom}, Failed, "", "ollama", 1, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			h := newHarness(t, &fakeFile{text: "x"}, tc.main, func(c *Config, _ *settings.Settings) { c.Select = &fakeSelector{text: "Good morning"} })
			h.fallback = tc.fallback
			if _, err := h.m.Start(StartRequest{Kind: store.KindTranslate, Target: slack}); err != nil {
				t.Fatal(err)
			}
			end := h.rec.wait(t)
			if end.State != tc.state || end.Result != tc.result || end.LLM.ID != tc.model {
				t.Errorf("end %s %q by %q, want %s %q by %q (problem %+v)", end.State, end.Result, end.LLM.ID, tc.state, tc.result, tc.model, end.Problem)
			}
			if n, m := len(tc.main.requests()), len(tc.fallback.requests()); n != tc.mainN || m != tc.fallbackN {
				t.Errorf("%d requests to the model, %d to the fallback; want %d, %d", n, m, tc.mainN, tc.fallbackN)
			}
			if es := h.hist.all(); len(es) != 1 || es[0].LLMProvider != tc.model || es[0].LLMModel != end.LLM.Model {
				t.Errorf("entries %+v", es)
			}
		})
	}
}

func TestTranslateTarget(t *testing.T) {
	s := settings.Defaults()
	for _, tc := range []struct {
		main, target, locale, override, want string
	}{
		{"", "", "en", "", "zh-Hans"},
		{"", "", "zh-Hans", "", "en"},
		{"zh", "", "en", "", "en"},
		{"en", "", "zh-Hans", "", "zh-Hans"},
		{"ja", "", "en", "", "en"},
		{"zh", "ja", "en", "", "ja"},
		{"zh", "ja", "en", "fr", "fr"},
	} {
		s.General.MainLanguage, s.Features.Translate.Target = tc.main, tc.target
		if got := TranslateTarget(s, tc.locale, tc.override); got != tc.want {
			t.Errorf("%+v: %q", tc, got)
		}
	}
}

// TestTranslateTargetOthers: Automatic is the first of the user's other
// languages, and a target the user picked turns the others off.
func TestTranslateTargetOthers(t *testing.T) {
	s := settings.Defaults()
	for _, tc := range []struct {
		main, others, target, want string
		back                       int
	}{
		{"zh", "ja en", "", "ja", 2},
		{"zh", "en ja", "", "en", 2},
		{"en", "ja zh", "", "ja", 2},
		{"en", "en zh", "", "zh-Hans", 2},
		{"zh", "ja en", "ko", "ko", 0},
	} {
		s.General.MainLanguage, s.General.OtherLanguages, s.Features.Translate.Target = tc.main, strings.Fields(tc.others), tc.target
		if got, back := TranslateTarget(s, "en", ""), TranslateOthers(s); got != tc.want || len(back) != tc.back {
			t.Errorf("%+v: %q, back %q", tc, got, back)
		}
	}
}

// TestTranslateDirection: Translate goes between the user's main
// language and the target by the source (#3897): a selection or speech
// already in the target goes into the main language; the rest, and a
// language the user picked on the card, keep the target. Scripts cannot
// tell English from French, so Latin into Latin keeps the target.
func TestTranslateDirection(t *testing.T) {
	for _, tc := range []struct {
		name, main, target, override, sel, want string
	}{
		{"Chinese into English", "zh", "", "", "早上好，团队。", "en"},
		{"English into Chinese", "zh", "", "", "Good morning, team.", "zh-Hans"},
		{"mostly Chinese, English words", "zh", "", "", "我用 Voxt 写 code", "en"},
		{"mostly English, a Chinese name", "zh", "", "", "Ask 张伟 about the release", "zh-Hans"},
		{"English main, Chinese into English", "en", "", "", "早上好", "en"},
		{"English main, English into Chinese", "en", "", "", "Good morning", "zh-Hans"},
		{"Japanese target, Japanese text", "zh", "ja", "", "おはようございます", "zh-Hans"},
		{"French target, English text", "en", "fr", "", "Good morning", "fr"},
		{"French target, French text", "en", "fr", "", "Bonjour, je suis en retard ce matin.", "en"},
		{"Spanish main, English into Spanish", "es", "en", "", "Where is the meeting this afternoon?", "es"},
		{"Spanish main, Spanish into English", "es", "en", "", "Hola, gracias por el trabajo.", "en"},
		{"Latin words that tell nothing apart", "en", "fr", "", "Voxt", "fr"},
		{"picked on the card", "zh", "", "en", "Good morning", "en"},
		{"digits only", "zh", "", "", "2026-11-12 10:00", "en"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			model := &fakeLLM{text: "x"}
			h := newHarness(t, &fakeFile{text: "x"}, model, func(c *Config, s *settings.Settings) {
				c.Select = &fakeSelector{text: tc.sel}
				s.General.MainLanguage, s.Features.Translate.Target = tc.main, tc.target
			})
			if _, err := h.m.Start(StartRequest{Kind: store.KindTranslate, Target: slack, TargetLanguage: tc.override}); err != nil {
				t.Fatal(err)
			}
			end := h.rec.wait(t)
			if end.TargetLanguage != tc.want {
				t.Errorf("into %q, want %q", end.TargetLanguage, tc.want)
			}
			name := compose.LanguageName(tc.want, compose.TemplateSet(tc.main))
			if reqs := model.requests(); len(reqs) == 0 || !strings.Contains(reqs[0].Messages[0].Content, name) {
				t.Errorf("the prompt does not say %q: %+v", name, reqs)
			}
			if es := h.hist.all(); len(es) != 1 || es[0].TargetLang != tc.want {
				t.Errorf("entries %+v", es)
			}
		})
	}
}

// TestTranslateBack: the prompt tells the model to write in the main
// language when all of the text is already in the target, for languages
// that share a script, which TranslateInto cannot tell apart (#4024). A
// language picked on the card stays. English text with Spanish as the
// main language TranslateInto tells apart by its common words: it goes
// into Spanish with no switch line.
func TestTranslateBack(t *testing.T) {
	for _, tc := range []struct {
		name, main, override string
		want                 bool
	}{
		{"Spanish main, English text", "es", "", false},
		{"picked on the card", "es", "en", false},
		{"main is the target", "en", "zh-Hans", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			model := &fakeLLM{text: "x"}
			h := newHarness(t, &fakeFile{text: "x"}, model, func(c *Config, s *settings.Settings) {
				c.Select = &fakeSelector{text: "Good morning, team."}
				s.General.MainLanguage = tc.main
			})
			if _, err := h.m.Start(StartRequest{Kind: store.KindTranslate, Target: slack, TargetLanguage: tc.override}); err != nil {
				t.Fatal(err)
			}
			h.rec.wait(t)
			reqs := model.requests()
			if len(reqs) == 0 {
				t.Fatal("no request")
			}
			if got := strings.Contains(reqs[0].Messages[0].Content, "translate it into Spanish instead"); got != tc.want {
				t.Errorf("switch line %v, want %v:\n%s", got, tc.want, reqs[0].Messages[0].Content)
			}
			if es := h.hist.all(); tc.main == "es" && tc.override == "" && (len(es) != 1 || es[0].TargetLang != "es") {
				t.Errorf("entries %+v, want the target Spanish", es)
			}
		})
	}
}

// TestRewriteFallbackDropsTheFirstModelsTitle: the first model streamed
// a title before it failed. Once the fallback takes over, no snapshot
// and no history entry shows that title next to the fallback's name:
// the swap starts the answer over, as asking again does.
func TestRewriteFallbackDropsTheFirstModelsTitle(t *testing.T) {
	boom := errors.New("503 overloaded")
	main, fallback := &fakeLLM{hang: true, hangOn: 1, hangDelta: `{"title":"First model's title","content":"Half`}, &fakeLLM{err: boom}
	h := newHarness(t, &fakeFile{text: " hello aura link "}, main, func(c *Config, _ *settings.Settings) {
		c.Select = &fakeSelector{}
		c.WriteTimeout = time.Second
	})
	h.fallback = fallback
	id, err := h.m.Start(StartRequest{Kind: store.KindRewrite, Target: slack})
	if err != nil {
		t.Fatal(err)
	}
	h.speak(id, 3)
	h.rec.waitFor(t, "the first model's title", func(s Snapshot) bool { return s.State == Composing && s.Title == "First model's title" })
	end := h.rec.wait(t)
	if end.State != Failed || end.Problem == nil || end.Problem.Code != ProblemLLM || end.LLM.ID != "ollama" {
		t.Errorf("end %+v", end)
	}
	for _, s := range h.rec.all() {
		if s.LLM.ID == "ollama" && s.Title == "First model's title" {
			t.Errorf("the fallback's snapshot keeps the first model's title: %+v", s)
		}
	}
	if es := h.hist.all(); len(es) != 1 || es[0].LLMProvider != "ollama" || es[0].Title != "" {
		t.Errorf("entries %+v", es)
	}
}

// TestRewriteReadsABrokenAnswer: an answer that is not whole JSON is
// shown, inserted and kept in History as the text it holds, not as JSON.
func TestRewriteReadsABrokenAnswer(t *testing.T) {
	const want = "Day 1: arrive.\nDay 2: Fushimi Inari."
	for _, tc := range []struct {
		name, answer, finish string
		pasted               []string
	}{
		{"cut off at the length limit", `{"title":"Kyoto","content":"Day 1: arrive.\nDay 2: Fushimi Inari.`, llm.FinishLength, nil},
		{"without its last brace", `{"title":"Kyoto","content":"Day 1: arrive.\nDay 2: Fushimi Inari."`, "", []string{want}},
		{"with a bare line break", "{\"title\":\"Kyoto\",\"content\":\"" + want + "\"}", "", []string{want}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			h := newHarness(t, &fakeFile{text: "plan two days in Kyoto"}, &fakeLLM{text: tc.answer, finish: tc.finish}, func(c *Config, s *settings.Settings) {
				c.Select = &fakeSelector{}
				rewriteNoCard(s)
			})
			id, err := h.m.Start(StartRequest{Kind: store.KindRewrite, Target: slack})
			if err != nil {
				t.Fatal(err)
			}
			h.speak(id, 3)
			if end := h.rec.wait(t); end.State != Done || end.Title != "Kyoto" || end.Result != want {
				t.Errorf("end %s %q %q (problem %+v), want %q", end.State, end.Title, end.Result, end.Problem, want)
			}
			if pasted := h.text.pastes(); !slices.Equal(pasted, tc.pasted) {
				t.Errorf("pasted %q, want %q", pasted, tc.pasted)
			}
			if es := h.hist.all(); len(es) != 1 || es[0].Result != want {
				t.Errorf("entries %+v, want the text %q", es, want)
			}
		})
	}
}

// TestRewriteKeepsTagsTheTypedTextNames: text typed into the Rewrite
// box is part of the input, so a tag it names stays in the answer
// instead of being removed as an echoed wrapper.
func TestRewriteKeepsTagsTheTypedTextNames(t *testing.T) {
	answer := "<typed_text>\nShip Friday.\n</typed_text>"
	h := newHarness(t, &fakeFile{text: "make it polite"}, &fakeLLM{text: answer}, func(c *Config, s *settings.Settings) {
		c.Select = &fakeSelector{text: "ship friday?"}
		c.BoxInput = func(context.Context) (string, [][]byte, error) {
			return "wrap the note in <typed_text> and </typed_text>", nil, nil
		}
	})
	id, err := h.m.Start(StartRequest{Kind: store.KindRewrite, Box: true, Target: slack})
	if err != nil {
		t.Fatal(err)
	}
	h.speak(id, 3)
	if end := h.rec.wait(t); end.State != Done || end.Result != answer {
		t.Fatalf("end %s %q %+v", end.State, end.Result, end.Problem)
	}
}

// TestFallbackChain: when the fallback fails too, the session asks the
// next model NextFallback opens, until one answers (#4862).
func TestFallbackChain(t *testing.T) {
	boom := errors.New("503 overloaded")
	main, fallback, third := &fakeLLM{err: boom}, &fakeLLM{err: boom}, &fakeLLM{text: "早安"}
	opened := 0
	h := newHarness(t, &fakeFile{text: "x"}, main, func(c *Config, _ *settings.Settings) {
		c.Select = &fakeSelector{text: "Good morning"}
		resolve := c.Resolve
		c.Resolve = func(ctx context.Context, kind Kind, s settings.Settings, speech bool) (Services, error) {
			svc, err := resolve(ctx, kind, s, speech)
			svc.NextFallback = func(ctx context.Context) (LLM, Model) {
				if ctx.Done() == nil {
					t.Error("the next fallback opens with a context the session cannot cancel")
				}
				opened++
				if opened > 1 {
					return nil, Model{}
				}
				return third, Model{ID: "lmstudio", Name: "LM Studio", Model: "qwen3"}
			}
			return svc, err
		}
	})
	h.fallback = fallback
	if _, err := h.m.Start(StartRequest{Kind: store.KindTranslate, Target: slack}); err != nil {
		t.Fatal(err)
	}
	end := h.rec.wait(t)
	if end.State != Done || end.Result != "早安" || end.LLM.ID != "lmstudio" {
		t.Errorf("end %s %q by %q, want Done %q by lmstudio (problem %+v)", end.State, end.Result, end.LLM.ID, "早安", end.Problem)
	}
	if a, b, c := len(main.requests()), len(fallback.requests()), len(third.requests()); a != 1 || b != 1 || c != 1 {
		t.Errorf("requests %d, %d, %d; want 1 each", a, b, c)
	}
	if opened != 1 {
		t.Errorf("opened %d models after the fallback, want 1: the third, once the fallback failed", opened)
	}
}

// TestFallbackAnswersOpensNoMore: the fallback answers, so the model
// after it is never opened (opening one may start a model server).
func TestFallbackAnswersOpensNoMore(t *testing.T) {
	main, fallback := &fakeLLM{err: errors.New("503 overloaded")}, &fakeLLM{text: "早安"}
	opened := 0
	h := newHarness(t, &fakeFile{text: "x"}, main, func(c *Config, _ *settings.Settings) {
		c.Select = &fakeSelector{text: "Good morning"}
		resolve := c.Resolve
		c.Resolve = func(ctx context.Context, kind Kind, s settings.Settings, speech bool) (Services, error) {
			svc, err := resolve(ctx, kind, s, speech)
			svc.NextFallback = func(context.Context) (LLM, Model) { opened++; return &fakeLLM{text: "x"}, Model{ID: "lmstudio"} }
			return svc, err
		}
	})
	h.fallback = fallback
	if _, err := h.m.Start(StartRequest{Kind: store.KindTranslate, Target: slack}); err != nil {
		t.Fatal(err)
	}
	if end := h.rec.wait(t); end.State != Done || end.Result != "早安" {
		t.Errorf("end %s %q", end.State, end.Result)
	}
	if opened != 0 {
		t.Errorf("opened %d more models while the fallback answered", opened)
	}
}
