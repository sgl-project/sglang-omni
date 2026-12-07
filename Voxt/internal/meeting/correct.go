package meeting

// The transcript's correction (#4018): after the final pass the language
// model fixes what speech recognition got wrong, with the dictionary and
// the speech context dictation sends, before the summary reads the text.

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"sync"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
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

// A correction request holds at most this many lines and runes of text. A
// whole meeting's transcript usually fits one request: every extra request
// is another full round trip of queueing on the language model. Variables
// only so a test can batch a small transcript the way a long one is.
var (
	correctBatchLines = 250
	correctBatchRunes = 20000
)

const correctionRequest = `You proofread a meeting transcript that speech recognition wrote. The user message is a JSON array of its lines: [{"i": number, "text": "..."}].`

// DefaultCorrectionStyle is the built-in transcript-correction behavior.
const DefaultCorrectionStyle = `1. Fix what recognition got wrong, from the context of the meeting: words and characters that sound like the right ones, misheard names, product names and terms (write the glossary's terms as it gives them), and the punctuation.
2. Drop stutters ("I I I") and filler sounds (um, uh, 嗯, 呃). Keep everything else as it was said, in the language it was said in: do not rewrite, summarize, translate, merge, split, reorder or add anything.
3. Leave a word you cannot make out as it is.`

const correctionResponse = `Answer with only a JSON array, one item for each line, with its i: [{"i": number, "text": "the corrected line"}].`

// correctionTurns tells the model that the transcript comes as several
// messages, as compose.TurnsNote does for a dictation's pieces.
const correctionTurns = `The transcript comes as several user messages, in the order it was said, and your answers to the earlier ones are already in the conversation. Answer only for the lines of the last message.`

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
	mt, segs, err := m.cfg.Store.Meeting(ctx, id)
	if err != nil {
		return err
	}
	if m.cfg.LLM == nil {
		return fmt.Errorf("meeting: no language model")
	}
	m.mu.Lock()
	overlap := m.cfg.correctOverlap
	m.mu.Unlock()
	var speculative map[string]string
	if overlap != nil && overlap.meeting == id {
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
	fixed := map[int]string{}
	var firstErr error
	c := &corrector{chat: chat, tc: tc, style: currentSettings.CorrectionStyle, tuning: m.cfg.tuning(), together: m.cfg.together(), log: m.cfg.Log, now: m.cfg.clock()}
	if overlap != nil && overlap.meeting == id && !c.tuning.CorrectSeparate {
		c.turns = overlap.liveTurns // the rest joins the conversation of the pieces corrected while it recorded
	}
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
		got, err := overlap.correctBatch(ctx, c, ask[i])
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
	if err := m.cfg.Store.UpdateSegmentTexts(ctx, mt.Seq, fixed); err != nil {
		return err
	}
	return firstErr
}

// correctionBatches splits the lines with text into requests.
func correctionBatches(segs []store.MeetingSegment) [][]store.MeetingSegment {
	return correctionBatchesOf(segs, correctBatchLines, correctBatchRunes)
}

// correctionBatchesOf splits them into batches of at most lines lines and
// runes runes (a longer line is a batch of its own).
func correctionBatchesOf(segs []store.MeetingSegment, lines, runes int) [][]store.MeetingSegment {
	var out [][]store.MeetingSegment
	var cur []store.MeetingSegment
	size := 0
	for _, s := range segs {
		if strings.TrimSpace(s.Text) == "" {
			continue
		}
		n := len([]rune(s.Text))
		if len(cur) > 0 && (len(cur) == lines || size+n > runes) {
			out = append(out, cur)
			cur, size = nil, 0
		}
		cur = append(cur, s)
		size += n
	}
	if len(cur) > 0 {
		out = append(out, cur)
	}
	return out
}

type correctLine struct {
	I    int    `json:"i"`
	Text string `json:"text"`
}

// corrector asks batches as a dictation's clean-up asks its parts
// (behavior.md 5.31c): the pieces recognised while the meeting records
// one after another, each as the next turn of one conversation (keep);
// the rest after it, together at a time, each joining that conversation
// (turns). settings.MeetingTuning.CorrectSeparate asks each on its own.
type corrector struct {
	chat     SummaryChat
	tc       TranscriptContext
	style    string
	tuning   settings.MeetingTuning
	together int
	turns    func() []llm.Message          // the conversation a batch joins; nil: none
	keep     func(ask, answer llm.Message) // a live batch's turn, for the batches after it
	log      func(msg string)
	now      func() time.Time // the meeting's clock, for the log's timing
}

// at is how many batches are asked at once: one when each is the next
// turn, else together.
func (c *corrector) at() int {
	if c.keep != nil {
		return 1
	}
	return max(c.together, 1)
}

// batches splits segs as the tuning says.
func (c *corrector) batches(segs []store.MeetingSegment) [][]store.MeetingSegment {
	return correctionBatchesOf(segs, settings.Or(c.tuning.CorrectBatchLines, correctBatchLines), settings.Or(c.tuning.CorrectBatchRunes, correctBatchRunes))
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
	var turns []llm.Message
	if c.turns != nil {
		turns = c.turns()
	}
	// The system prompt stays the same from batch to batch, so the service's
	// prompt cache keeps the turns before: the pieces' conversation says so
	// from its first turn, as a dictation's does (compose.TurnsNote).
	system, glossary := correctSystem(tc, text.String(), style)
	if c.keep != nil || len(turns) > 0 {
		system += "\n\n" + correctionTurns
	}
	ask := llm.Message{Role: llm.User, Content: glossary + string(user)}
	msgs := append([]llm.Message{{Role: llm.System, Content: system}}, turns...)
	start := c.now()
	resp, err := chat.Chat(ctx, llm.Request{Temperature: &zero, Thinking: thinking, Messages: append(msgs, ask)})
	if c.log != nil {
		c.log(fmt.Sprintf("correction batch of %d lines (%d earlier turns, thinking %s): %d output tokens, %v in all, failed %t",
			len(batch), len(turns)/2, thinking.Effort, resp.Usage.CompletionTokens, c.now().Sub(start).Round(time.Millisecond), err != nil))
	}
	if err != nil {
		return nil, err
	}
	got := parseCorrection(resp.Text, batch)
	// An empty answer is no turn: the Messages API refuses one.
	if c.keep != nil && strings.TrimSpace(resp.Text) != "" && len(got) > 0 {
		c.keep(ask, llm.Message{Role: llm.Assistant, Content: resp.Text})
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
			out[l.I] = t
		}
	}
	return out
}
