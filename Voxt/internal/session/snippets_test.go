package session

import (
	"context"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/snippet"
)

var testSnippets = []snippet.Snippet{
	{ID: "1", Trigger: "my email address", Text: "ruiling@example.com"},
	{ID: "2", Trigger: "intro email", Text: "Hey, would love to find some time to chat."},
}

func withSnippets(c *Config, _ *settings.Settings) {
	c.Snippets = func(context.Context) ([]snippet.Snippet, error) { return testSnippets, nil }
}

// TestSnippets: a dictation that is only a trigger is its snippet as
// saved, without the language model; a trigger in a dictation is
// replaced after the clean-up, which therefore cannot change the snippet;
// the history keeps the speech as recognised.
func TestSnippets(t *testing.T) {
	for _, c := range []struct {
		name, said, cleaned, result string
		asked                       bool // the language model was asked
	}{
		{"only a trigger", "My email address.", "unused", "ruiling@example.com", false},
		{"in a sentence", "send it to my email address please", "Send it to my email address, please.", "Send it to ruiling@example.com, please.", true},
		{"none", "hello there", "Hello there.", "Hello there.", true},
		// The model kept the marks but changed the words inside them.
		{"changed inside", "send it to my email address please", "Send it to ⟦my e-mail⟧, please.", "Send it to ruiling@example.com, please.", true},
		// No trigger was said: one the model wrote is its own wording.
		{"written by the model", "send it to my mail please", "Send it to my email address, please.", "Send it to my email address, please.", true},
		{"said one, wrote another", "send the intro email please", "Send ⟦intro email⟧ to my email address, please.", "Send Hey, would love to find some time to chat. to my email address, please.", true},
	} {
		t.Run(c.name, func(t *testing.T) {
			model := &fakeLLM{text: c.cleaned}
			h := newHarness(t, &fakeFile{text: c.said}, model, withSnippets)
			h.speak(h.start(), 5)
			end := h.rec.wait(t)
			if end.State != Done || end.Result != c.result || end.Raw != c.said {
				t.Fatalf("%s: result %q, raw %q", end.State, end.Result, end.Raw)
			}
			if asked := len(model.requests()) > 0; asked != c.asked {
				t.Errorf("the language model asked: %v, want %v", asked, c.asked)
			}
			if e := h.hist.all(); len(e) != 1 || e[0].Result != c.result || e[0].RawText != c.said {
				t.Errorf("history %+v", e)
			}
		})
	}
}

// TestSnippetsWithoutModel: without a language model the triggers are
// replaced in the text as recognised.
func TestSnippetsWithoutModel(t *testing.T) {
	h := newHarness(t, &fakeFile{text: "here is the intro email for you"}, nil, withSnippets)
	h.speak(h.start(), 5)
	if end := h.rec.wait(t); end.Result != "here is the Hey, would love to find some time to chat. for you" {
		t.Fatalf("result %q", end.Result)
	}
}

// TestSnippetsMarkedForTheModel: the model gets the triggers marked and
// the rule to keep them; a dictation without one gets neither.
func TestSnippetsMarkedForTheModel(t *testing.T) {
	for _, c := range []struct {
		said string
		mark bool
	}{{"send it to my email address please", true}, {"hello there", false}} {
		model := &fakeLLM{text: "Done."}
		h := newHarness(t, &fakeFile{text: c.said}, model, withSnippets)
		h.speak(h.start(), 5)
		h.rec.wait(t)
		reqs := model.requests()
		if len(reqs) == 0 {
			t.Fatalf("%q: the model was not asked", c.said)
		}
		var all strings.Builder
		for _, m := range reqs[len(reqs)-1].Messages {
			all.WriteString(m.Content)
		}
		got := all.String()
		if marked := strings.Contains(got, "⟦my email address⟧"); marked != c.mark {
			t.Errorf("%q: trigger marked %v, want %v", c.said, marked, c.mark)
		}
		if rule := strings.Contains(got, "is a trigger for one of the user's saved snippets"); rule != c.mark {
			t.Errorf("%q: rule in the prompt %v, want %v", c.said, rule, c.mark)
		}
	}
}

// TestRetrySnippets: Retry makes an entry as a session would: a trigger
// alone is its snippet, a marked trigger the model kept is replaced, and
// without the model the text as recognised has its snippets.
func TestRetrySnippets(t *testing.T) {
	for _, c := range []struct {
		name, said, cleaned, result string
		model                       bool
	}{
		{"only a trigger", "My email address.", "unused", "ruiling@example.com", true},
		{"marked", "send it to my email address please", "Send it to ⟦my e-mail⟧, please.", "Send it to ruiling@example.com, please.", true},
		{"no model", "send it to my email address please", "", "send it to ruiling@example.com please", false},
	} {
		t.Run(c.name, func(t *testing.T) {
			var model LLM
			fake := &fakeLLM{text: c.cleaned}
			if c.model {
				model = fake
			}
			h, e := retryHarness(t, &fakeFile{text: c.said}, model, false)
			h.m.cfg.Snippets = func(context.Context) ([]snippet.Snippet, error) { return testSnippets, nil }
			out, err := h.m.Retry(context.Background(), RetryRequest{Entry: e})
			if err != nil {
				t.Fatal(err)
			}
			if out.Result != c.result || strings.ContainsAny(out.Result, snippet.Open+snippet.Close) {
				t.Errorf("result %q, want %q", out.Result, c.result)
			}
			if c.name == "only a trigger" && len(fake.requests()) != 0 {
				t.Error("the language model was asked")
			}
		})
	}
}

// TestSnippetsChangeNothingElse: with snippets saved, a dictation with
// none of their triggers is cleaned up as without them: the same
// request, the same text, long speech in pieces too.
func TestSnippetsChangeNothingElse(t *testing.T) {
	long := strings.Repeat("this is a long sentence without a trigger and ", 40) + "the end"
	for _, said := range []string{"hello aura link", "请把文件发给我，谢谢", long} {
		run := func(cfg func(*Config, *settings.Settings)) (string, []string) {
			model := &fakeLLM{text: "Cleaned ⟦up⟧."}
			h := newHarness(t, &fakeFile{text: said}, model, cfg)
			h.speak(h.start(), 5)
			end := h.rec.wait(t)
			var msgs []string
			for _, r := range model.requests() {
				for _, m := range r.Messages {
					msgs = append(msgs, string(m.Role)+": "+m.Content)
				}
			}
			return end.Result, msgs
		}
		plain, plainReqs := run(nil)
		with, withReqs := run(withSnippets)
		if with != plain || strings.Join(withReqs, "\n") != strings.Join(plainReqs, "\n") {
			t.Errorf("%.20q: with snippets %q, without %q; requests the same: %v", said, with, plain, strings.Join(withReqs, "\n") == strings.Join(plainReqs, "\n"))
		}
	}
}

// TestSnippetsFittedToTheirSentence (wall 162): a snippet placed inside a
// longer dictation goes through the clean-up once more, its text in place,
// so the layout around it fits; an answer that changed the snippet is not
// used, one that only made its line break a comma is.
func TestSnippetsFittedToTheirSentence(t *testing.T) {
	for _, c := range []struct{ name, second, result string }{
		{"fitted", "Send it to ruiling@example.com please.", "Send it to ruiling@example.com please."},
		{"snippet changed", "Send it to ruiling@example.org please.", "Send it to ruiling@example.com, please."},
	} {
		t.Run(c.name, func(t *testing.T) {
			model := &fakeLLM{texts: []string{"Send it to ⟦my email address⟧, please.", c.second}}
			h := newHarness(t, &fakeFile{text: "send it to my email address please"}, model, withSnippets)
			h.speak(h.start(), 5)
			if end := h.rec.wait(t); end.State != Done || end.Result != c.result {
				t.Fatalf("%s: result %q, want %q", end.State, end.Result, c.result)
			}
			reqs := model.requests()
			if len(reqs) != 2 {
				t.Fatalf("%d requests, want 2", len(reqs))
			}
			msgs := reqs[1].Messages
			if got := msgs[len(msgs)-1].Content; !strings.Contains(got, "ruiling@example.com") || strings.Contains(got, "⟦") {
				t.Fatalf("second request %q", got)
			}
		})
	}
	// An address on two lines goes inline, its line break a comma.
	address := func(c *Config, _ *settings.Settings) {
		c.Snippets = func(context.Context) ([]snippet.Snippet, error) {
			return []snippet.Snippet{{ID: "3", Trigger: "my address", Text: "1 Main Street\nZIP 100080"}}, nil
		}
	}
	const inline = "Mail it to 1 Main Street, ZIP 100080, please."
	model := &fakeLLM{texts: []string{"Mail it to ⟦my address⟧, please.", inline}}
	h := newHarness(t, &fakeFile{text: "mail it to my address please"}, model, address)
	h.speak(h.start(), 5)
	if end := h.rec.wait(t); end.State != Done || end.Result != inline {
		t.Fatalf("%s: result %q, want %q", end.State, end.Result, inline)
	}
}

// Wall 162: a snippet whose text holds its own trigger is in the result
// once; the second request gets it unmarked.
func TestSnippetHoldingItsTriggerFittedOnce(t *testing.T) {
	const result = "Mail it to company address: 1 Main Street, please."
	address := func(c *Config, _ *settings.Settings) {
		c.Snippets = func(context.Context) ([]snippet.Snippet, error) {
			return []snippet.Snippet{{ID: "4", Trigger: "company address", Text: "company address: 1 Main Street"}}, nil
		}
	}
	model := &fakeLLM{texts: []string{"Mail it to ⟦company address⟧, please.", result}}
	h := newHarness(t, &fakeFile{text: "mail it to company address please"}, model, address)
	h.speak(h.start(), 5)
	if end := h.rec.wait(t); end.State != Done || end.Result != result {
		t.Fatalf("%s: result %q, want %q", end.State, end.Result, result)
	}
	reqs := model.requests()
	if len(reqs) != 2 || strings.Contains(reqs[1].Messages[len(reqs[1].Messages)-1].Content, "⟦") {
		t.Fatalf("%d requests, second %+v", len(reqs), reqs[len(reqs)-1].Messages)
	}
}

// Wall 162: when the clean-up's deadline passes while the snippets are
// being fitted, the first clean-up is delivered, not the speech as
// recognised.
func TestSnippetFitPastTheDeadlineKeepsTheCleanUp(t *testing.T) {
	clock := newSoftDeadlineClock()
	model := &fakeLLM{texts: []string{"Send it to ⟦my email address⟧, please."}, hang: true, hangOn: 2, hangDelta: "second pass"}
	h := newHarness(t, &fakeFile{text: "send it to my email address please"}, model, func(c *Config, s *settings.Settings) {
		withSnippets(c, s)
		cleanupLatencyConfig(clock, true)(c, s)
	})
	id := h.start()
	h.speak(id, 5)
	h.rec.waitFor(t, "the second request streaming", func(s Snapshot) bool { return s.ID == id && strings.Contains(s.Draft, "second pass") })
	clock.Advance(cleanupSoftDeadlineTestDuration)
	clock.Fire(t, 0)
	end := h.rec.waitFor(t, "the end", func(s Snapshot) bool { return s.ID == id && s.State.Ended() })
	if want := "Send it to ruiling@example.com, please."; end.Result != want {
		t.Fatalf("%s: result %q, want %q", end.State, end.Result, want)
	}
}

// Wall 162: Skip while the snippets are being fitted delivers the first
// clean-up, not the speech as recognised.
func TestSnippetFitSkippedKeepsTheCleanUp(t *testing.T) {
	model := &fakeLLM{texts: []string{"Send it to ⟦my email address⟧, please."}, hang: true, hangOn: 2, hangDelta: "second pass"}
	h := newHarness(t, &fakeFile{text: "send it to my email address please"}, model, withSnippets)
	id := h.start()
	h.speak(id, 5)
	h.rec.waitFor(t, "the second request streaming", func(s Snapshot) bool { return s.ID == id && strings.Contains(s.Draft, "second pass") })
	h.m.SkipLLM(id)
	end := h.rec.waitFor(t, "the end", func(s Snapshot) bool { return s.ID == id && s.State.Ended() })
	if want := "Send it to ruiling@example.com, please."; end.Result != want {
		t.Fatalf("%s: result %q, want %q", end.State, end.Result, want)
	}
}

// snippetPattern lets a line break become a comma and spaces beside
// Chinese characters change, and nothing else.
func TestSnippetPattern(t *testing.T) {
	for _, c := range []struct {
		snippet, text string
		kept          bool
	}{
		{"北京市海淀区中关村大街 1 号\n邮编 100080", "寄到北京市海淀区中关村大街1号，邮编100080。", true},
		{"1 Main Street\nZIP 100080", "to 1 Main Street, ZIP 100080, please", true},
		{"1 Main Street\nZIP 100080", "to 1 Main Street ZIP 100080", true},
		{"New York", "NewYork", false},
		{"1,000 units", "1000 units", false},
		{"ruiling@example.com", "ruiling@example.org", false},
	} {
		if got := snippetPattern(c.snippet).MatchString(c.text); got != c.kept {
			t.Errorf("%q in %q: %v, want %v", c.snippet, c.text, got, c.kept)
		}
	}
}
