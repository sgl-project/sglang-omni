package meeting

import (
	"context"
	"encoding/json"
	"fmt"
	"maps"
	"math"
	"slices"
	"strings"
	"unicode"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
)

const (
	// FollowUpWindowWords is the transcript context of a meeting follow-up,
	// in words as compose counts them, where a Chinese character is a word:
	// Voxt 1.x's 6000 characters of a Chinese meeting. The transcript is cut
	// into windows of this size, as a summary's are (SummaryWindows), to
	// pick the relevant ones.
	FollowUpWindowWords = 6000
	followUpMaxWindows  = 3
	// followUpPieceWords is how finely startAndEnd cuts.
	followUpPieceWords = 100
)

// DefaultFollowUpPrompt is the meeting follow-up system template (Voxt 1.x transcript-follow-up.txt).
const DefaultFollowUpPrompt = `You are Voxt's transcript follow-up assistant.

Answer the user's follow-up question about the transcript.

Rules:
1. Use the transcript as the primary source of truth.
2. Use the summary and previous chat only as compressed context; if they conflict with the transcript, trust the transcript.
3. Reply in the user's main language.
4. Answer directly and concisely.
5. Do not invent facts. If the transcript does not contain the answer, clearly say that the transcript does not provide enough information.
6. Return plain text only. Do not use JSON or markdown code fences.

User main language: {{USER_MAIN_LANGUAGE}}

Current summary:
{{CURRENT_SUMMARY}}

Transcript:
{{TRANSCRIPT}}`

// ChatMessage is one stored follow-up turn in meetings.chat (Voxt 1.x TranscriptSummaryChatMessage).
type ChatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// ParseChatMessages decodes meetings.chat JSON.
func ParseChatMessages(raw string) ([]ChatMessage, error) {
	raw = strings.TrimSpace(raw)
	if raw == "" || raw == "[]" {
		return nil, nil
	}
	var out []ChatMessage
	if err := json.Unmarshal([]byte(raw), &out); err != nil {
		return nil, err
	}
	return out, nil
}

// EncodeChatMessages stores follow-up turns on the meeting row.
func EncodeChatMessages(msgs []ChatMessage) (string, error) {
	if len(msgs) == 0 {
		return "[]", nil
	}
	b, err := json.Marshal(msgs)
	return string(b), err
}

type followUpScoredWindow struct {
	idx    int
	score  float64
	window string
}

// RelevantFollowUpContext picks transcript windows for a question (Voxt 1.x MeetingSummaryContextPlanning).
func RelevantFollowUpContext(transcript, question string) string {
	windows := SummaryWindows(transcript, FollowUpWindowWords)
	if len(windows) == 0 {
		return ""
	}
	joined := strings.Join(windows, "\n\n")
	if len(windows) <= followUpMaxWindows && compose.Words(joined) <= FollowUpWindowWords {
		return joined
	}
	terms := followUpSearchTerms(question)
	if len(terms) == 0 || followUpGlobalQuestion(question) {
		return startAndEnd(transcript, FollowUpWindowWords)
	}
	ranked := make([]followUpScoredWindow, len(windows))
	lower := make([]string, len(windows))
	for i, w := range windows {
		ranked[i] = followUpScoredWindow{idx: i, window: w}
		lower[i] = strings.ToLower(w)
	}
	// In order, so that equal windows add up to equal scores.
	for _, term := range slices.Sorted(maps.Keys(terms)) {
		counts := make([]float64, len(windows))
		holders := 0
		for i := range lower {
			counts[i] = float64(strings.Count(lower[i], term))
			if counts[i] > 0 {
				holders++
			}
		}
		// As BM25 weighs words: one that every window has ("the", "什么") says
		// little about which to read, and many of one word are not many words.
		n, h := float64(len(windows)), float64(holders)
		rarity := math.Log(1 + (n-h+0.5)/(h+0.5))
		for i, count := range counts {
			ranked[i].score += rarity * count / (count + 1)
		}
	}
	for i := 0; i < len(ranked); i++ {
		for j := i + 1; j < len(ranked); j++ {
			a, b := ranked[i], ranked[j]
			swap := false
			if a.score != b.score {
				swap = a.score < b.score
			} else {
				swap = a.idx > b.idx
			}
			if swap {
				ranked[i], ranked[j] = ranked[j], ranked[i]
			}
		}
	}
	if ranked[0].score == 0 { // a question in another language, or in other words
		return startAndEnd(transcript, FollowUpWindowWords)
	}
	limit := followUpMaxWindows
	if limit < 1 {
		limit = 1
	}
	if limit > len(ranked) {
		limit = len(ranked)
	}
	selected := ranked[:limit]
	return joinFollowUpSelectedWindows(selected, FollowUpWindowWords)
}

// startAndEnd is the start and the end of a text longer than most words,
// half of most each, cut between its lines (a long line at its sentences).
func startAndEnd(text string, most int) string {
	pieces := compose.PiecesOf(text, followUpPieceWords)
	var start, end strings.Builder
	first, left := 0, most/2
	for ; first < len(pieces) && compose.Words(pieces[first].Text) <= left; first++ {
		start.WriteString(pieces[first].Text + pieces[first].After)
		left -= compose.Words(pieces[first].Text)
	}
	last := len(pieces)
	left += most - most/2 // what the start left over goes to the end
	for ; last > first && compose.Words(pieces[last-1].Text) <= left; last-- {
		left -= compose.Words(pieces[last-1].Text)
	}
	for _, p := range pieces[last:] {
		end.WriteString(p.Text + p.After)
	}
	return strings.TrimSpace(start.String()) + "\n\n" + strings.TrimSpace(end.String())
}

// joinFollowUpSelectedWindows merges ranked windows under max words, preferring high-score text when over budget.
func joinFollowUpSelectedWindows(selected []followUpScoredWindow, max int) string {
	if len(selected) == 0 {
		return ""
	}
	order := append([]followUpScoredWindow(nil), selected...)
	for i := 0; i < len(order); i++ {
		for j := i + 1; j < len(order); j++ {
			a, b := order[i], order[j]
			swap := false
			if a.score != b.score {
				swap = a.score < b.score
			} else if a.idx != b.idx {
				swap = a.idx > b.idx
			}
			if swap {
				order[i], order[j] = order[j], order[i]
			}
		}
	}
	var parts []string
	total := 0
	for _, s := range order {
		w := s.window
		n := compose.Words(w)
		if total+n <= max {
			parts = append(parts, w)
			total += n
			continue
		}
		remaining := max - total
		if remaining <= 0 {
			break
		}
		if s.score > 0 || len(parts) == 0 {
			parts = append(parts, compose.Head(w, remaining))
		}
		break
	}
	return strings.TrimSpace(strings.Join(parts, "\n\n"))
}

func followUpSearchTerms(text string) map[string]struct{} {
	lower := strings.ToLower(text)
	terms := map[string]struct{}{}
	var word []rune
	flush := func() {
		if len(word) >= 2 {
			terms[string(word)] = struct{}{}
		}
		word = word[:0]
	}
	for _, r := range lower {
		if unicode.IsLetter(r) || unicode.IsDigit(r) {
			word = append(word, r)
			continue
		}
		flush()
	}
	flush()
	var cjk []rune
	for _, r := range []rune(lower) {
		if r >= 0x3400 && r <= 0x9FFF {
			cjk = append(cjk, r)
		}
	}
	if len(cjk) >= 2 {
		for i := 0; i < len(cjk)-1; i++ {
			terms[string(cjk[i:i+2])] = struct{}{}
		}
	}
	return terms
}

func followUpGlobalQuestion(question string) bool {
	normalized := strings.ToLower(strings.TrimSpace(question))
	for _, hint := range []string{
		"overall", "entire", "whole meeting", "summary",
		"总结", "整体", "全程", "整个会议",
	} {
		if strings.Contains(normalized, hint) {
			return true
		}
	}
	return false
}

// RenderFollowUpSystem fills the follow-up system prompt.
func RenderFollowUpSystem(mainLanguage string, summary *Summary, transcriptContext string) string {
	out := DefaultFollowUpPrompt
	lang := strings.TrimSpace(mainLanguage)
	if lang == "" {
		lang = transcriptLanguage
	}
	out = strings.ReplaceAll(out, asr.VarUserMainLanguage, lang)
	out = strings.ReplaceAll(out, "{{CURRENT_SUMMARY}}", formatFollowUpSummary(summary))
	out = strings.ReplaceAll(out, "{{TRANSCRIPT}}", strings.TrimSpace(transcriptContext))
	return strings.TrimSpace(out) + "\n\n" + OwnWordsRule
}

func formatFollowUpSummary(summary *Summary) string {
	if summary == nil || (strings.TrimSpace(summary.Body) == "" && len(summary.Takeaways) == 0 && len(summary.Todos) == 0 && strings.TrimSpace(summary.Title) == "") {
		return "No generated summary is available yet."
	}
	var b strings.Builder
	fmt.Fprintf(&b, "Title: %s\nBody:\n%s\n", summary.Title, summary.Body)
	if len(summary.Takeaways) > 0 {
		b.WriteString("\nTakeaways:\n")
		for i, item := range summary.Takeaways {
			fmt.Fprintf(&b, "%d. %s\n", i+1, item)
		}
	}
	b.WriteString("\nTODO:\n")
	if len(summary.Todos) == 0 {
		b.WriteString("None")
	} else {
		for i, todo := range summary.Todos {
			if i > 0 {
				b.WriteByte('\n')
			}
			fmt.Fprintf(&b, "%d. %s", i+1, todo)
		}
	}
	return b.String()
}

// BuildFollowUpRequest builds a multi-turn chat request with history in order.
func BuildFollowUpRequest(mainLanguage string, summary *Summary, transcriptContext string, history []ChatMessage, question string) llm.Request {
	msgs := []llm.Message{{Role: llm.System, Content: RenderFollowUpSystem(mainLanguage, summary, transcriptContext)}}
	for _, h := range history {
		role := llm.User
		if h.Role == "assistant" {
			role = llm.Assistant
		}
		msgs = append(msgs, llm.Message{Role: role, Content: h.Content})
	}
	msgs = append(msgs, llm.Message{Role: llm.User, Content: strings.TrimSpace(question)})
	return llm.Request{Messages: msgs}
}

// AnswerFollowUp sends question against transcript context and returns the assistant reply text.
func AnswerFollowUp(ctx context.Context, chat SummaryChat, mainLanguage, transcript string, summary *Summary, history []ChatMessage, question string, onDelta func(string)) (string, error) {
	if chat == nil {
		return "", fmt.Errorf("meeting: no language model")
	}
	transcript = strings.TrimSpace(transcript)
	question = strings.TrimSpace(question)
	if transcript == "" {
		return "", fmt.Errorf("meeting: no transcript")
	}
	if question == "" {
		return "", fmt.Errorf("meeting: empty question")
	}
	contextText := RelevantFollowUpContext(transcript, question)
	req := BuildFollowUpRequest(mainLanguage, summary, contextText, history, question)
	req.OnDelta = onDelta
	resp, err := chat.Chat(ctx, req)
	if err != nil {
		return "", err
	}
	return strings.TrimSpace(resp.Text), nil
}
