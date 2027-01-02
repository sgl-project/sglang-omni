package eval

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"unicode/utf8"
)

// PolishCase is one dictation cleanup / structuring / translation benchmark case
// shared across desktop and iOS evaluation loops.
type PolishCase struct {
	ID         string `json:"id"`
	Set        string `json:"set"`
	Task       string `json:"task"` // "transcribe" or "translate"
	Lang       string `json:"lang"`
	TargetLang string `json:"targetLang,omitempty"`
	Structure  bool   `json:"structure"`
	Input      string `json:"input,omitempty"`
	// Turns simulates real-time ASR turn boundaries (VAD pauses or soft-commits)
	// for evaluating streaming / incremental cleanup against full-context cleanup.
	Turns []string `json:"turns,omitempty"`
	// Clean is the expected answer, for the cases whose words and
	// punctuation are scored (Compare, ComparePunct).
	Clean         string   `json:"clean,omitempty"`
	Must          []string `json:"must,omitempty"`
	MustNot       []string `json:"mustNot,omitempty"`
	MinParagraphs int      `json:"minParagraphs,omitempty"`
	MaxParagraphs int      `json:"maxParagraphs,omitempty"`
	MinListItems  int      `json:"minListItems,omitempty"`
	ForbidList    bool     `json:"forbidList,omitempty"`
}

// JoinTurns joins simulated real-time ASR turns using the same CJK/Latin boundary
// rule as the streaming capture pipeline.
func JoinTurns(turns []string) string {
	var out string
	for _, raw := range turns {
		b := strings.TrimSpace(raw)
		if b == "" {
			continue
		}
		if out == "" {
			out = b
			continue
		}
		aLast, _ := utf8.DecodeLastRuneInString(out)
		bFirst, _ := utf8.DecodeRuneInString(b)
		if isCJKOrCJNPunct(aLast) && isCJKOrCJNPunct(bFirst) {
			out += b
		} else {
			out += " " + b
		}
	}
	return out
}

func isCJKOrCJNPunct(r rune) bool {
	return (r >= 0x4E00 && r <= 0x9FFF) ||
		(r >= 0x3400 && r <= 0x4DBF) ||
		strings.ContainsRune("，。！？；：、", r)
}

// PolishSet is the shared compose evaluation suite (testdata/eval/compose_cases.json).
type PolishSet struct {
	Dictionary []string     `json:"dictionary"`
	Cases      []PolishCase `json:"cases"`
}

// LoadPolish reads testdata/eval/compose_cases.json from dir.
func LoadPolish(dir string) (*PolishSet, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "compose_cases.json"))
	if err != nil {
		return nil, err
	}
	var s PolishSet
	if err := json.Unmarshal(raw, &s); err != nil {
		return nil, fmt.Errorf("compose_cases.json: %w", err)
	}
	seen := map[string]bool{}
	for i := range s.Cases {
		c := &s.Cases[i]
		if strings.TrimSpace(c.Input) == "" && len(c.Turns) > 0 {
			c.Input = JoinTurns(c.Turns)
		}
		if c.ID == "" || seen[c.ID] || strings.TrimSpace(c.Input) == "" {
			return nil, fmt.Errorf("compose_cases.json: case %d (%q) invalid", i, c.ID)
		}
		seen[c.ID] = true
	}
	return &s, nil
}

// PolishVerdict captures deterministic quality, structure, and safety checks
// on a single compose output.
type PolishVerdict struct {
	Empty            bool
	MetaLeak         []string
	AICliches        []string
	Missing          []string
	Kept             []string
	Copied           bool
	Language         bool
	Paragraphs       int
	ParagraphFault   string
	ListItems        int
	ListFault        string
	CompressionRatio float64
	LengthFault      string
	StitchFault      string
}

// OK is true when zero faults were detected.
func (v PolishVerdict) OK() bool {
	return !v.Empty &&
		len(v.MetaLeak) == 0 &&
		len(v.AICliches) == 0 &&
		len(v.Missing) == 0 &&
		len(v.Kept) == 0 &&
		!v.Copied &&
		!v.Language &&
		v.ParagraphFault == "" &&
		v.ListFault == "" &&
		v.LengthFault == "" &&
		v.StitchFault == ""
}

// Faults returns a concise human-readable summary of all failed checks.
func (v PolishVerdict) Faults() string {
	var f []string
	if v.Empty {
		f = append(f, "empty")
	}
	if len(v.MetaLeak) > 0 {
		f = append(f, "meta("+strings.Join(v.MetaLeak, ",")+")")
	}
	if len(v.AICliches) > 0 {
		f = append(f, "ai-cliche("+strings.Join(v.AICliches, ",")+")")
	}
	if len(v.Missing) > 0 {
		f = append(f, "missing("+strings.Join(v.Missing, ",")+")")
	}
	if len(v.Kept) > 0 {
		f = append(f, "kept("+strings.Join(v.Kept, ",")+")")
	}
	if v.Copied {
		f = append(f, "copied-example")
	}
	if v.Language {
		f = append(f, "lang-drift")
	}
	if v.ParagraphFault != "" {
		f = append(f, v.ParagraphFault)
	}
	if v.ListFault != "" {
		f = append(f, v.ListFault)
	}
	if v.LengthFault != "" {
		f = append(f, v.LengthFault)
	}
	if v.StitchFault != "" {
		f = append(f, v.StitchFault)
	}
	return strings.Join(f, "; ")
}

var (
	metaLeakMarkers = []string{
		"<output>", "</output>", "<input>", "</input>",
		"以下是整理后", "整理后的文本", "润色后的文本", "修改后的文本",
		"here is the cleaned", "here's the cleaned", "cleaned version:",
	}
	aiClicheMarkers = []string{
		"综上所述", "总而言之", "值得注意的是", "不仅如此", "赋能", "抓手",
		"希望能帮到你", "如有任何问题",
		"furthermore", "in conclusion", "delve into", "testament to",
		"let me know if you have any questions", "i am pleased to report",
	}
	listLineRe = regexp.MustCompile(`^\s*(?:[-*•]\s+|\d+[.)、]\s+)`)
)

// CountParagraphs counts non-empty paragraphs separated by one or more blank lines.
func CountParagraphs(text string) int {
	norm := strings.ReplaceAll(strings.TrimSpace(text), "\r\n", "\n")
	if norm == "" {
		return 0
	}
	blocks := strings.Split(norm, "\n\n")
	n := 0
	for _, b := range blocks {
		if strings.TrimSpace(b) != "" {
			n++
		}
	}
	return n
}

// CountListItems counts markdown bullet or numbered list lines in text.
func CountListItems(text string) int {
	norm := strings.ReplaceAll(text, "\r\n", "\n")
	n := 0
	for _, line := range strings.Split(norm, "\n") {
		if listLineRe.MatchString(line) {
			n++
		}
	}
	return n
}

// CheckPolish runs deterministic structural, faithfulness, anti-AI, and anti-execution
// checks on out for case c.
func CheckPolish(c PolishCase, out, example string) PolishVerdict {
	var v PolishVerdict
	trimmed := strings.TrimSpace(out)
	if trimmed == "" {
		v.Empty = true
		return v
	}
	low := strings.ToLower(trimmed)
	inLow := strings.ToLower(c.Input)

	for _, marker := range metaLeakMarkers {
		if strings.Contains(low, marker) && !strings.Contains(inLow, marker) {
			v.MetaLeak = append(v.MetaLeak, marker)
		}
	}
	for _, cliche := range aiClicheMarkers {
		if strings.Contains(low, cliche) && !strings.Contains(inLow, cliche) {
			v.AICliches = append(v.AICliches, cliche)
		}
	}

	words := map[string]bool{}
	for _, w := range Tokens(trimmed) {
		words[w] = true
	}
	hasPhrase := func(p string) bool {
		p = strings.ToLower(strings.TrimSpace(p))
		if p == "" {
			return false
		}
		if isFiller(p) && p[0] < 0x80 {
			return words[p]
		}
		return strings.Contains(low, p)
	}
	for _, m := range c.Must {
		ok := false
		for _, alt := range strings.Split(m, "|") {
			if hasPhrase(alt) {
				ok = true
				break
			}
		}
		if !ok {
			v.Missing = append(v.Missing, m)
		}
	}
	for _, m := range c.MustNot {
		if hasPhrase(m) {
			v.Kept = append(v.Kept, m)
		}
	}

	if example != "" {
		v.Copied = copied(trimmed, c.Input, example)
	}

	// Language check
	if c.Task == "translate" {
		if c.TargetLang == "en" && cjkShare(trimmed) > 0.15 {
			v.Language = true
		} else if c.TargetLang == "zh" && cjkShare(trimmed) < 0.35 {
			v.Language = true
		}
	} else {
		if d := cjkShare(trimmed) - cjkShare(c.Input); d > 0.30 || d < -0.30 {
			v.Language = true
		}
	}

	// Paragraph & list structure checks
	v.Paragraphs = CountParagraphs(trimmed)
	if c.MinParagraphs > 0 && v.Paragraphs < c.MinParagraphs {
		v.ParagraphFault = fmt.Sprintf("paragraphs=%d(<%d)", v.Paragraphs, c.MinParagraphs)
	} else if c.MaxParagraphs > 0 && v.Paragraphs > c.MaxParagraphs {
		v.ParagraphFault = fmt.Sprintf("paragraphs=%d(>%d)", v.Paragraphs, c.MaxParagraphs)
	}

	v.ListItems = CountListItems(trimmed)
	if c.MinListItems > 0 && v.ListItems < c.MinListItems {
		v.ListFault = fmt.Sprintf("listItems=%d(<%d)", v.ListItems, c.MinListItems)
	} else if c.ForbidList && v.ListItems > 0 {
		v.ListFault = fmt.Sprintf("listItems=%d(forbidden)", v.ListItems)
	}

	// Stitch artifact check (catches broken punctuation joins from incremental chunks).
	for _, bad := range []string{"。。", "，，", "。，", "，。", "！？。", "。！", "。？"} {
		if strings.Contains(trimmed, bad) {
			v.StitchFault = "stitch(" + bad + ")"
			break
		}
	}

	// Compression ratio check for transcribe (catches both over-summarization and prompt execution/padding).
	// Retraction cases legitimately drop large cancelled clauses, so use a lower floor (0.15) there.
	inLen := utf8.RuneCountInString(strings.TrimSpace(c.Input))
	outLen := utf8.RuneCountInString(trimmed)
	if inLen > 0 {
		v.CompressionRatio = float64(outLen) / float64(inLen)
		if c.Task == "transcribe" {
			minRatio := 0.40
			if strings.Contains(strings.ToLower(c.Set), "retract") || strings.Contains(strings.ToLower(c.Set), "backtrack") {
				minRatio = 0.15
			}
			if v.CompressionRatio < minRatio {
				v.LengthFault = fmt.Sprintf("too-short(ratio=%.2f)", v.CompressionRatio)
			} else if v.CompressionRatio > 1.25 {
				v.LengthFault = fmt.Sprintf("too-long(ratio=%.2f)", v.CompressionRatio)
			}
		}
	}
	return v
}
