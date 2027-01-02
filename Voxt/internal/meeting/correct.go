package meeting

// The transcript's correction (#4018): after the final pass the language
// model fixes what speech recognition got wrong, with the dictionary and
// the speech context dictation sends, before the summary reads the text.

import (
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TranscriptContext is the user's context for correcting a transcript.
type TranscriptContext struct {
	// Terms are the dictionary's enabled terms, Notes its notes and Speech
	// the speech context (settings.Dictionary), as dictation sends them.
	Terms  []compose.Term
	Notes  string
	Speech string
}

const correctionRequest = `You proofread a meeting transcript that speech recognition wrote. The user message is a JSON array of its lines: [{"i": number, "text": "..."}].`

// DefaultCorrectionStyle is the built-in transcript-correction behavior.
const DefaultCorrectionStyle = `1. Fix what recognition got wrong, from the context of the meeting: words and characters that sound like the right ones, misheard names, product names and terms (write the glossary's terms as it gives them), and the punctuation.
2. Drop only filler sounds (um, uh, 嗯, 呃) and a single word stuttered on the spot ("I I I" becomes "I"). Keep every other word as it was said, in the language it was said in, even when it looks redundant: repeated words and phrases, false starts, and the words a speaker takes back ("ten, no, twenty" stays as it is). Leave numbers in the form recognition wrote them, words or digits. Do not rewrite, shorten, summarize, translate, merge, split, reorder or add anything.
3. Leave a word you cannot make out as it is.`

const correctionResponse = `Answer with only a JSON array, one item for each line, with its i: [{"i": number, "text": "the corrected line"}].`

// correctionGlossaryUser is the system prompt's line for a dictionary
// whose terms come in the user message.
const correctionGlossaryUser = `The user message may start with a glossary of the terms its lines mention, before the JSON array: write those terms as it gives them.`

const correctPrompt = correctionRequest + "\n\n" + DefaultCorrectionStyle + "\n\n" + correctionResponse

// correctionThinking bounds the reasoning a reasoning model does before
// proofreading: the full budget costs tens of seconds per batch and can
// exhaust the service's output limit on degenerate text. Services without
// such a field see no change (applyThinking), and a service that rejects
// the field gets the request retried without it (OpenAI.chat's relax).
// It is a cap: a preset whose settings turn thinking off (DeepSeek's)
// keeps it off rather than reasoning at low effort.
var correctionThinking = &llm.Thinking{Mode: llm.ThinkEffort, Effort: "low", Cap: true}

// CorrectTranscript has the language model correct a stored meeting's
// lines in place: their times, speakers and order stay. A line the
// answer leaves out or empties stays as it was recognised, and so does a
// whole batch whose request fails; the other batches still land, in one
// atomic save (the same per-part fallback as dictation, behavior.md
// 5.31a). The lines corrected while the meeting recorded or during the
// final pass are reused, not asked again; the rest join the conversation
// of the pieces corrected while it recorded, as a dictation's rest does.
func (m *Manager) CorrectTranscript(ctx context.Context, id string) error {
	ctx = local.Background(ctx)
	mt, segs, err := m.cfg.Store.Meeting(ctx, id)
	if err != nil {
		return err
	}
	if m.cfg.LLM == nil {
		return fmt.Errorf("meeting: no language model")
	}
	overlap := m.overlapFor(id)
	var speculative map[string]string
	if overlap != nil {
		speculative = overlap.take()
	}
	currentSettings := m.cfg.Settings()
	chat, err := m.cfg.LLM(ctx, currentSettings.LLM)
	if err != nil {
		return err
	}
	var tc TranscriptContext
	if m.cfg.Context != nil {
		tc = m.cfg.Context(ctx)
	}
	tc = tc.withContext(mt.Context)
	fixed := map[int]string{}
	var firstErr error
	c := &corrector{chat: chat, tc: tc, style: currentSettings.CorrectionStyle, tuning: m.cfg.tuning(), clean: m.cfg.clean(), together: m.cfg.together(), log: m.cfg.Log, now: m.cfg.clock()}
	var rest []store.MeetingSegment
	for _, s := range segs {
		t, ok := speculative[s.Text]
		if !ok {
			rest = append(rest, s)
		} else if t != s.Text {
			fixed[s.Idx] = t
		}
	}
	ask := c.batches(rest)
	errs := make([]error, len(ask))
	var mu sync.Mutex
	llm.Together(len(ask), c.at(), func(i int) {
		got, err := c.batch(ctx, ask[i])
		mu.Lock()
		defer mu.Unlock()
		if errs[i] = err; err != nil {
			return // this batch's lines stay as recognised; the rest land
		}
		for _, s := range ask[i] {
			if t, ok := got[s.Idx]; ok && t != s.Text {
				fixed[s.Idx] = t
			}
		}
	})
	for _, err := range errs {
		if err != nil {
			firstErr = err
			break
		}
	}
	// A failed save still lands nothing: no half-written transcript.
	if err := m.saveCorrection(ctx, mt, fixed); err != nil {
		return err
	}
	return firstErr
}

// saveCorrection writes the corrected lines, after a final pass that runs:
// the pass saves nothing when the lines it began with have changed. Lines it
// replaced have new indexes, so an old line's correction touches none of them.
func (m *Manager) saveCorrection(ctx context.Context, mt store.Meeting, fixed map[int]string) error {
	for {
		m.mu.Lock()
		pass, running := m.finalizing[mt.ID]
		if !running {
			defer m.mu.Unlock() // no pass begins during the write
			return m.cfg.Store.UpdateSegmentTexts(ctx, mt.Seq, fixed)
		}
		m.mu.Unlock()
		select {
		case <-pass.done:
		case <-ctx.Done():
			return ctx.Err()
		}
	}
}

// CorrectAndSummarize corrects a stored meeting's transcript, then
// summarizes it, also when the correction failed: the summary then reads
// the lines as recognised, as it does after a meeting ends
// (correctAndSummarize). It returns the first error.
func (m *Manager) CorrectAndSummarize(ctx context.Context, id string) error {
	err := m.CorrectTranscript(ctx, id)
	return cmp.Or(err, m.GenerateMeetingSummary(ctx, id))
}

type correctLine struct {
	I    int    `json:"i"`
	Text string `json:"text"`
}

// corrector asks batches of a dictation's part size (behavior.md 5.31c),
// each on its own, together at a time: as turns, the weekly-meeting
// benchmark's 52-minute meeting took 63 times the prompt tokens, was no
// faster, and kept fewer terms.
type corrector struct {
	chat     SummaryChat
	tc       TranscriptContext
	style    string
	tuning   settings.MeetingTuning
	clean    settings.CleanTuning // a dictation's part size and switches
	together int
	log      func(msg string)
	now      func() time.Time // the meeting's clock, for the log's timing
}

// at is how many batches are asked at once.
func (c *corrector) at() int { return max(c.together, 1) }

// conversation is the turns of the summary asked while a meeting records
// (summary_live.go): each request's message and its answer, in order.
type conversation struct {
	mu    sync.Mutex
	turns []llm.Message
}

// tooLong reports a request the model refused as longer than its context:
// in words Voxt knows as a context limit, or a plain 400 (some services
// say it in other words).
func tooLong(err error) bool {
	c := llm.Code(err)
	return c == llm.CodeContextLength || c == llm.CodeBadRequest
}

func (v *conversation) get() []llm.Message {
	v.mu.Lock()
	defer v.mu.Unlock()
	return slices.Clone(v.turns)
}

// add keeps a batch's message and answer; an empty answer is an empty
// array, the turn a batch with nothing to fix would get.
func (v *conversation) add(asked llm.Message, answer string) {
	v.mu.Lock()
	defer v.mu.Unlock()
	v.turns = append(v.turns, asked, llm.Message{Role: llm.Assistant, Content: cmp.Or(strings.TrimSpace(answer), "[]")})
}

// batches groups the lines with text into requests as a dictation groups
// its sentences into parts (compose.Batches): of at most the dictation's
// part size in words (settings.CleanTuning.PartWords), a longer line alone.
func (c *corrector) batches(segs []store.MeetingSegment) [][]store.MeetingSegment {
	var lines []store.MeetingSegment
	var sizes []int
	for _, s := range segs {
		if strings.TrimSpace(s.Text) != "" {
			lines, sizes = append(lines, s), append(sizes, compose.Words(s.Text))
		}
	}
	var out [][]store.MeetingSegment
	for _, k := range compose.Batches(sizes, settings.Or(c.clean.PartWords, compose.PieceWords)) {
		out, lines = append(out, lines[:k]), lines[k:]
	}
	return out
}

// batch asks for one batch; it returns the corrected text by segment
// index, without the lines the answer has no text for.
func (c *corrector) batch(ctx context.Context, batch []store.MeetingSegment) (map[int]string, error) {
	chat, tc, style := c.chat, c.tc, c.style
	lines := make([]correctLine, len(batch))
	var text strings.Builder
	for i, s := range batch {
		lines[i] = correctLine{I: s.Idx, Text: s.Text}
		text.WriteString(s.Text + "\n")
	}
	user, err := json.Marshal(lines)
	if err != nil {
		return nil, err
	}
	zero := 0.0
	thinking := correctionThinking
	if effort := c.tuning.CorrectThinking; effort != "" {
		thinking = &llm.Thinking{Mode: llm.ThinkEffort, Effort: effort, Cap: true}
	}
	// Each batch on its own, not as turns of one conversation as a
	// dictation's parts go (behavior.md 5.31c). The system prompt is the
	// same from batch to batch, so the service's prompt cache keeps it.
	system, glossary := correctSystem(tc, text.String(), style)
	msgs := []llm.Message{{Role: llm.System, Content: system}, {Role: llm.User, Content: glossary + string(user)}}
	start := c.now()
	resp, err := chat.Chat(ctx, llm.Request{Temperature: &zero, Thinking: thinking, Messages: msgs})
	took := c.now().Sub(start).Round(time.Millisecond)
	var got map[int]string
	if err == nil {
		got = parseCorrection(resp.Text, batch)
	}
	if c.log != nil {
		// Lines answered shows an answer the JSON parse lost; cached shows the system prompt reused;
		// thinking is what went out, which the user's settings may have lowered.
		c.log(fmt.Sprintf("correction batch of %d lines (thinking %s): %d lines answered, %d output tokens, %v in all (%d prompt, %d cached), failed %t",
			len(batch), cmp.Or(resp.Effort, "default"), len(got), resp.Usage.CompletionTokens, took, resp.Usage.PromptTokens, resp.Usage.CachedTokens, err != nil))
	}
	if err != nil {
		return nil, err
	}
	return got, nil
}

// correctSystem is the system prompt: the rules, then the user's context;
// and what opens a batch's user message. A dictionary too large to send
// whole sends the terms text mentions there, as dictation does, so the
// system prompt is the same for every batch.
func correctSystem(tc TranscriptContext, text, style string) (string, string) {
	prompt := correctPrompt
	if style = strings.TrimSpace(style); style != "" {
		prompt = correctionRequest + "\n\n" + style + "\n\n" + correctionResponse
	}
	parts := []string{prompt}
	if s := strings.TrimSpace(tc.Speech); s != "" {
		parts = append(parts, "What the meeting is about, in the user's words:\n"+s)
	}
	var user string
	if g := compose.Glossary(tc.Terms, "", compose.English); g != "" { // the whole dictionary: it is small
		parts = append(parts, "Glossary:\n"+g)
	} else if g := compose.Glossary(tc.Terms, text, compose.English); g != "" {
		parts = append(parts, correctionGlossaryUser)
		user = "Glossary of the terms in these lines:\n" + g + "\n\n"
	}
	if n := strings.TrimSpace(tc.Notes); n != "" {
		parts = append(parts, "The user's dictionary notes:\n"+n)
	}
	return strings.Join(parts, "\n\n"), user
}

// parseCorrection reads the answer's array (bare or in a code fence);
// an answer that does not parse corrects nothing.
func parseCorrection(raw string, batch []store.MeetingSegment) map[int]string {
	start, end := strings.IndexByte(raw, '['), strings.LastIndexByte(raw, ']')
	out := map[int]string{}
	if start < 0 || end < start {
		return out
	}
	var lines []correctLine
	if json.Unmarshal([]byte(raw[start:end+1]), &lines) != nil {
		return out
	}
	asked := map[int]bool{}
	for _, s := range batch {
		asked[s.Idx] = true
	}
	for _, l := range lines {
		if t := strings.TrimSpace(l.Text); t != "" && asked[l.I] {
			if !hasWords(t) {
				t = "" // every word was a filler ("嗯" → "。"): the line goes
			}
			out[l.I] = t
		}
	}
	return out
}
