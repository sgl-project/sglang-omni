package meeting

import (
	"context"
	"fmt"
	"strings"
	"sync"
	"unicode/utf8"

	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
)

const (
	maxTranslateBatchSentences = 4
	maxTranslateBatchRunes     = 240
	maxTranslateScheduledBatch = 9
)

// TranslateBatches groups pending segments into LLM batches (Voxt 1.x limits).
func TranslateBatches(pending []Segment) [][]Segment {
	var batches [][]Segment
	var cur []Segment
	var runes int
	flush := func() {
		if len(cur) == 0 {
			return
		}
		batches = append(batches, cur)
		cur = nil
		runes = 0
	}
	for _, seg := range pending {
		text := strings.TrimSpace(seg.Text)
		if text == "" {
			continue
		}
		n := utf8.RuneCountInString(text)
		if len(cur) > 0 && (len(cur) >= maxTranslateBatchSentences || runes+n > maxTranslateBatchRunes) {
			flush()
		}
		cur = append(cur, seg)
		runes += n
	}
	flush()
	return batches
}

// TranslationQueue caps outstanding translation batches and drops the oldest when over limit.
type TranslationQueue struct {
	batches [][]Segment
}

// Len is the number of scheduled batches.
func (q *TranslationQueue) Len() int { return len(q.batches) }

// Push appends a batch, evicting the oldest when more than nine batches are queued.
func (q *TranslationQueue) Push(batch []Segment) {
	if len(batch) == 0 {
		return
	}
	q.batches = append(q.batches, batch)
	for len(q.batches) > maxTranslateScheduledBatch {
		q.batches = q.batches[1:]
	}
}

// Pop removes the next batch.
func (q *TranslationQueue) Pop() ([]Segment, bool) {
	if len(q.batches) == 0 {
		return nil, false
	}
	b := q.batches[0]
	q.batches = q.batches[1:]
	return b, true
}

// TranslationChat translates a batch of segments through a language model.
type TranslationChat interface {
	Chat(ctx context.Context, req llm.Request) (llm.Response, error)
}

// TranslateBatchPrompt builds the user message for a translation batch.
func TranslateBatchPrompt(targetLang string, batch []Segment) string {
	var b strings.Builder
	name := compose.LanguageName(targetLang, compose.English)
	fmt.Fprintf(&b, "Translate each line into %s. Reply with one translated line per input line, same order, no numbering. Repeat a line already in %s unchanged.\n\n", name, name)
	for _, seg := range batch {
		fmt.Fprintln(&b, strings.TrimSpace(seg.Text))
	}
	return strings.TrimSpace(b.String())
}

// ParseTranslationLines splits model output into per-segment translations.
func ParseTranslationLines(batch []Segment, raw string) []string {
	lines := strings.Split(strings.TrimSpace(raw), "\n")
	out := make([]string, 0, len(batch))
	for i := range batch {
		if i >= len(lines) {
			out = append(out, "")
			continue
		}
		out = append(out, strings.TrimSpace(lines[i]))
	}
	return out
}

// LiveTranslator serializes realtime meeting translation (one batch at a time).
// Once it runs, Chat, Target and Main change only through SetTarget.
type LiveTranslator struct {
	Chat   TranslationChat
	Target string
	// Main is the user's main language when Target is Automatic (Translate's
	// rule, session.TranslateInto): a line already in Target goes into Main
	// instead. "" when the user picked Target: every line goes into it.
	Main   string
	OnDone func(segIdx int, translation string)

	mu    sync.Mutex
	queue TranslationQueue
	busy  bool
}

// Reset clears queued work for a new meeting.
func (t *LiveTranslator) Reset() {
	t.mu.Lock()
	t.queue = TranslationQueue{}
	t.busy = false
	t.mu.Unlock()
}

// SetTarget changes the language mid-meeting; a nil chat keeps the one set.
func (t *LiveTranslator) SetTarget(target, main string, chat TranslationChat) {
	t.mu.Lock()
	t.Target, t.Main = target, main
	if chat != nil {
		t.Chat = chat
	}
	t.mu.Unlock()
}

// Enqueue schedules segments when live translation is enabled.
func (t *LiveTranslator) Enqueue(pending []Segment) {
	if t == nil {
		return
	}
	t.mu.Lock()
	on := t.Chat != nil && strings.TrimSpace(t.Target) != ""
	t.mu.Unlock()
	if !on {
		return
	}
	for _, batch := range TranslateBatches(pending) {
		t.mu.Lock()
		t.queue.Push(batch)
		start := !t.busy
		t.busy = true
		t.mu.Unlock()
		if start {
			go t.drain()
		}
	}
}

func (t *LiveTranslator) drain() {
	for {
		t.mu.Lock()
		batch, ok := t.queue.Pop()
		if !ok {
			t.busy = false
			t.mu.Unlock()
			return
		}
		chat, target, main := t.Chat, t.Target, t.Main
		t.mu.Unlock()
		if len(batch) == 0 {
			continue
		}
		for _, group := range byTarget(batch, target, main) {
			t.translate(chat, group.target, group.segs)
		}
	}
}

// sameText: a "translation" that only repeats the line (it was already in
// the target language) is not shown under it.
func sameText(translation, original string) bool {
	return strings.EqualFold(strings.Join(strings.Fields(translation), " "), strings.Join(strings.Fields(original), " "))
}

type targetGroup struct {
	target string
	segs   []Segment
}

// byTarget splits batch by the language each line goes into, in order.
func byTarget(batch []Segment, target, main string) []targetGroup {
	var groups []targetGroup
	for _, seg := range batch {
		into := target
		if main != "" {
			into = session.TranslateInto(target, main, seg.Text)
		}
		if n := len(groups); n > 0 && groups[n-1].target == into {
			groups[n-1].segs = append(groups[n-1].segs, seg)
			continue
		}
		groups = append(groups, targetGroup{target: into, segs: []Segment{seg}})
	}
	return groups
}

func (t *LiveTranslator) translate(chat TranslationChat, target string, segs []Segment) {
	prompt := TranslateBatchPrompt(target, segs)
	resp, err := chat.Chat(context.Background(), llm.Request{Messages: []llm.Message{{Role: llm.User, Content: prompt}}})
	if err != nil || t.OnDone == nil {
		return
	}
	lines := ParseTranslationLines(segs, resp.Text)
	for i, seg := range segs {
		if i < len(lines) && lines[i] != "" && !sameText(lines[i], seg.Text) {
			t.OnDone(seg.StoreIdx, lines[i])
		}
	}
}
