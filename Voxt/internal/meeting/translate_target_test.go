package meeting_test

import (
	"context"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
)

// echoChat answers each line of the prompt: Chinese stays as it is (it is
// already in the target language), English becomes "译:" + the line.
type echoChat struct{ prompts []string }

func (c *echoChat) Chat(_ context.Context, req llm.Request) (llm.Response, error) {
	prompt := req.Messages[0].Content
	c.prompts = append(c.prompts, prompt)
	body := strings.TrimSpace(strings.TrimSuffix(strings.TrimPrefix(req.Messages[len(req.Messages)-1].Content, "<input>"), "</input>"))
	var out []string
	for _, line := range strings.Split(body, "\n") {
		if strings.ContainsAny(line, "好的") {
			out = append(out, line)
		} else {
			out = append(out, "译:"+line)
		}
	}
	return llm.Response{Text: strings.Join(out, "\n")}, nil
}

// TestLiveTranslatorSkipsEchoes: a line the model repeats (already in the
// target language) gets no translation; the prompt names the language.
func TestLiveTranslatorSkipsEchoes(t *testing.T) {
	chat := &echoChat{}
	var mu sync.Mutex
	got := map[int]string{}
	done := make(chan struct{}, 2)
	tr := &meeting.LiveTranslator{Chat: chat, Target: "zh-Hans", OnDone: func(_ uint64, i int, text string) {
		mu.Lock()
		got[i] = text
		mu.Unlock()
		done <- struct{}{}
	}}
	tr.Enqueue([]meeting.Segment{{StoreIdx: 1, Text: "Ship it."}, {StoreIdx: 2, Text: " 好的 "}, {StoreIdx: 3, Text: "Then test."}})
	for range 2 {
		select {
		case <-done:
		case <-time.After(2 * time.Second):
			t.Fatal("no translation")
		}
	}
	mu.Lock()
	defer mu.Unlock()
	if len(got) != 2 || got[1] != "译:Ship it." || got[3] != "译:Then test." {
		t.Fatalf("translations %v, want lines 1 and 3 only", got)
	}
	if !strings.Contains(chat.prompts[0], "Simplified Chinese") {
		t.Fatalf("prompt %q does not name the language", chat.prompts[0])
	}
}

// langChat answers each line with "<language>:" and the line, the
// language taken from the prompt.
type langChat struct {
	mu      sync.Mutex
	prompts []string
}

func (c *langChat) Chat(_ context.Context, req llm.Request) (llm.Response, error) {
	prompt := req.Messages[0].Content
	c.mu.Lock()
	c.prompts = append(c.prompts, prompt)
	c.mu.Unlock()
	body := strings.TrimSpace(strings.TrimSuffix(strings.TrimPrefix(req.Messages[len(req.Messages)-1].Content, "<input>"), "</input>"))
	name := "English"
	if strings.Contains(prompt, "Simplified Chinese") {
		name = "Simplified Chinese"
	}
	var out []string
	for _, line := range strings.Split(body, "\n") {
		out = append(out, name+":"+line)
	}
	return llm.Response{Text: strings.Join(out, "\n")}, nil
}

// TestLiveTranslatorAutomaticFlips: on Automatic (Main set), as in
// Translate, a line already in the target goes into the main language; a
// target the user picked takes every line.
func TestLiveTranslatorAutomaticFlips(t *testing.T) {
	for _, tc := range []struct {
		name, main string
		want       map[int]string
	}{
		{"automatic", "zh", map[int]string{1: "Simplified Chinese:Ship it.", 2: "English:我来跟进。"}},
		{"picked", "", map[int]string{1: "English:Ship it.", 2: "English:我来跟进。"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var mu sync.Mutex
			got := map[int]string{}
			done := make(chan struct{}, 2)
			tr := &meeting.LiveTranslator{Chat: &langChat{}, Target: "en", Main: tc.main, OnDone: func(_ uint64, i int, text string) {
				mu.Lock()
				got[i] = text
				mu.Unlock()
				done <- struct{}{}
			}}
			tr.Enqueue([]meeting.Segment{{StoreIdx: 1, Text: "Ship it."}, {StoreIdx: 2, Text: "我来跟进。"}})
			for range 2 {
				select {
				case <-done:
				case <-time.After(2 * time.Second):
					t.Fatalf("translations so far %v", got)
				}
			}
			mu.Lock()
			defer mu.Unlock()
			for i, want := range tc.want {
				if got[i] != want {
					t.Errorf("line %d: %q, want %q", i, got[i], want)
				}
			}
		})
	}
}

// TestLiveTranslatorTargetChanges: the language changes while lines are
// being translated (run with -race).
func TestLiveTranslatorTargetChanges(t *testing.T) {
	const n = 9
	done := make(chan struct{}, n)
	tr := &meeting.LiveTranslator{Chat: &langChat{}, Target: "en", OnDone: func(uint64, int, string) { done <- struct{}{} }}
	changed := make(chan struct{})
	go func() {
		defer close(changed)
		for i := range n {
			tr.SetTarget([]string{"en", "zh-Hans"}[i%2], "", nil)
		}
	}()
	for i := range n {
		tr.Enqueue([]meeting.Segment{{StoreIdx: i, Text: "Ship it."}})
	}
	<-changed
	for i := range n {
		select {
		case <-done:
		case <-time.After(2 * time.Second):
			t.Fatalf("%d of %d lines translated", i, n)
		}
	}
}

// fixedChat gives the same answer to every request.
type fixedChat string

func (c fixedChat) Chat(context.Context, llm.Request) (llm.Response, error) {
	return llm.Response{Text: string(c)}, nil
}

// TestLiveTranslatorBlankLines: blank lines a model puts between its lines
// do not move a translation under the wrong sentence; one it leaves for a
// sentence keeps the others in place.
func TestLiveTranslatorBlankLines(t *testing.T) {
	for _, tc := range []struct {
		name, answer string
		want         map[int]string
	}{
		{"between the lines", "一\n\n二\n\n三", map[int]string{1: "一", 2: "二", 3: "三"}},
		{"with spaces", "一\r\n \r\n二\r\n三", map[int]string{1: "一", 2: "二", 3: "三"}},
		{"for a sentence", "一\n\n三", map[int]string{1: "一", 3: "三"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			type line struct {
				idx  int
				text string
			}
			lines := make(chan line, 3)
			tr := &meeting.LiveTranslator{Chat: fixedChat(tc.answer), Target: "zh-Hans", OnDone: func(_ uint64, i int, text string) { lines <- line{i, text} }}
			tr.Enqueue([]meeting.Segment{{StoreIdx: 1, Text: "One."}, {StoreIdx: 2, Text: "Two."}, {StoreIdx: 3, Text: "Three."}})
			for range tc.want {
				select {
				case got := <-lines:
					if tc.want[got.idx] != got.text {
						t.Errorf("line %d: %q, want %q", got.idx, got.text, tc.want[got.idx])
					}
				case <-time.After(2 * time.Second):
					t.Fatal("a translation is missing")
				}
			}
		})
	}
}
