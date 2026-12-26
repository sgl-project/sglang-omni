package meeting

import (
	"fmt"
	"strconv"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

// SummarySource is one recording input when synthesizing a single combined summary
// across multiple chronological sessions (N:M artifact lineage).
type SummarySource struct {
	ID           string
	Title        string
	DateLabel    string
	DurationMS   int64
	Transcript   string
	Segments     []Segment
	SpeakerNames map[string]string
	Notes        []SessionNote
}

// FormatMultiSessionTranscript formats 1..N recordings chronologically into a single
// structured transcript record with clear session boundaries, returning the merged
// record, summed duration, and session-scoped typed live notes.
func FormatMultiSessionTranscript(sources []SummarySource) (string, time.Duration, []SessionNote) {
	if len(sources) == 0 {
		return "", 0, nil
	}
	var blocks []string
	var totalDuration time.Duration
	var mergedNotes []SessionNote
	idx := 0
	for _, src := range sources {
		var body string
		if len(src.Segments) > 0 {
			body = TranscriptRecordWithNotes(src.Segments, src.SpeakerNames, src.Notes)
		}
		if body == "" {
			body = strings.TrimSpace(src.Transcript)
		}
		if body == "" {
			continue
		}
		idx++
		durMS := max(src.DurationMS, int64(0))
		if durMS == 0 {
			for _, sg := range src.Segments {
				if ms := sg.End.Milliseconds(); ms > durMS {
					durMS = ms
				}
			}
		}
		totalDuration += time.Duration(durMS) * time.Millisecond

		title := strings.TrimSpace(src.Title)
		dateLabel := strings.TrimSpace(src.DateLabel)
		var meta []string
		if dateLabel != "" {
			meta = append(meta, dateLabel)
		}
		if durMS > 0 {
			meta = append(meta, formatNoteClock(durMS))
		}
		header := fmt.Sprintf("=== Session %d", idx)
		if title != "" {
			header += ": " + title
		}
		if len(meta) > 0 {
			header += " (" + strings.Join(meta, ", ") + ")"
		}
		header += " ==="
		blocks = append(blocks, header+"\n"+body)

		for _, n := range src.Notes {
			txt := strings.TrimSpace(n.Text)
			if txt == "" {
				continue
			}
			scoped := n
			if len(sources) > 1 {
				scoped.Text = fmt.Sprintf("[Session %d] %s", idx, txt)
			}
			mergedNotes = append(mergedNotes, scoped)
		}
	}
	return strings.TrimSpace(strings.Join(blocks, "\n\n")), totalDuration, mergedNotes
}

const bookmarkWindowMS int64 = 10_000

// SessionNote is a user bookmark or typed live note captured during recording.
type SessionNote struct {
	TimestampMS int64  `json:"timestampMS"`
	Kind        string `json:"kind,omitempty"`
	Text        string `json:"text,omitempty"`
}

func (n SessionNote) isBookmark() bool {
	kind := strings.ToLower(strings.TrimSpace(n.Kind))
	return kind == "bookmark" || (kind == "" && strings.TrimSpace(n.Text) == "")
}

func formatNoteClock(ms int64) string {
	if ms < 0 {
		ms = 0
	}
	secs := ms / 1000
	return fmt.Sprintf("%02d:%02d", secs/60, secs%60)
}

// TemplateFocus maps built-in summary template IDs to focused instructions that
// keep the exact same structured JSON schema.
func TemplateFocus(templateID string) string {
	switch strings.ToLower(strings.TrimSpace(templateID)) {
	case "", "default":
		return ""
	case "executive":
		return "Focus style (Executive Brief): Write a tight, decision-first executive summary suitable for leadership scanning in 30 seconds. Lead with outcomes and decisions, keep the narrative crisp and high-signal, and limit takeaways to the 3–5 highest-impact conclusions, metrics, or risks."
	case "detailed":
		return "Focus style (Detailed Notes): Provide a thorough, structured narrative preserving full discussion context, key arguments, trade-offs, figures, and open questions across topics. Include comprehensive takeaways covering every major theme discussed."
	case "one_on_one":
		return "Focus style (1:1 Check-in): Emphasize feedback exchanged, progress updates, blockers, career or coaching topics, mutual commitments, and agreed next steps between participants."
	case "actions":
		return "Focus style (Action Items): Keep the narrative summary brief and direct, and prioritize extracting every explicit or implied commitment, deliverable, owner, dependency, and deadline into concrete takeaways and todo_list items."
	default:
		return ""
	}
}

// TranscriptRecordWithNotes formats segments for summary prompts and annotates
// any segment within ±10s of a bookmark note with `[★ Marked at mm:ss]`.
func TranscriptRecordWithNotes(segs []Segment, names map[string]string, notes []SessionNote) string {
	var bookmarks []int64
	for _, n := range notes {
		if n.isBookmark() {
			bookmarks = append(bookmarks, max(n.TimestampMS, int64(0)))
		}
	}
	lines := make([]string, 0, len(segs))
	for _, seg := range segs {
		text := strings.TrimSpace(seg.Text)
		if text == "" {
			continue
		}
		line := fmt.Sprintf("%s：%s", SpeakerLabel(seg.Speaker, names), text)
		if len(bookmarks) > 0 {
			startMS := max(seg.Start.Milliseconds(), int64(0))
			endMS := max(seg.End.Milliseconds(), startMS)
			var markers []string
			seen := map[string]bool{}
			for _, ts := range bookmarks {
				var dist int64
				switch {
				case ts < startMS:
					dist = startMS - ts
				case ts > endMS:
					dist = ts - endMS
				default:
					dist = 0
				}
				if dist <= bookmarkWindowMS {
					tag := fmt.Sprintf("[★ Marked at %s]", formatNoteClock(ts))
					if !seen[tag] {
						seen[tag] = true
						markers = append(markers, tag)
					}
				}
			}
			if len(markers) > 0 {
				line = strings.Join(markers, " ") + " " + line
			}
		}
		lines = append(lines, line)
	}
	return strings.TrimSpace(strings.Join(lines, "\n"))
}

// formatTypedNotesSection builds the high-priority user notes section injected
// before Transcript: when the user entered typed live notes during recording.
func formatTypedNotesSection(notes []SessionNote) string {
	var items []string
	for _, n := range notes {
		txt := strings.TrimSpace(n.Text)
		if txt == "" {
			continue
		}
		if n.TimestampMS > 0 {
			items = append(items, fmt.Sprintf("- [%s] %s", formatNoteClock(n.TimestampMS), txt))
		} else {
			items = append(items, "- "+txt)
		}
	}
	if len(items) == 0 {
		return ""
	}
	return "User's live notes (high priority — anchor the summary and takeaways around these points where supported by the transcript):\n" + strings.Join(items, "\n")
}

// RenderSummaryPromptWithOptions fills summary template variables and cleanly
// injects optional typed live notes (before Transcript:), built-in TemplateID
// focus guidance, and user steering instructions while preserving JSON output.
func RenderSummaryPromptWithOptions(template, mainLanguage, transcriptRecord string, chars int, templateID, instruction string, notes []SessionNote) string {
	if strings.TrimSpace(template) == "" {
		template = DefaultSummaryPrompt
	}
	out := strings.TrimSpace(template)
	if !strings.Contains(out, asr.VarUserMainLanguage) {
		out += "\n\nUser main language: " + strings.TrimSpace(mainLanguage)
	} else {
		out = strings.ReplaceAll(out, asr.VarUserMainLanguage, strings.TrimSpace(mainLanguage))
	}
	out = strings.ReplaceAll(out, VarSummaryChars, strconv.Itoa(max(chars, SummaryChars(0))))

	notesBlock := formatTypedNotesSection(notes)
	if strings.Contains(out, VarTranscriptRecord) {
		if notesBlock != "" {
			if idx := strings.Index(out, "Transcript:\n"); idx >= 0 {
				out = out[:idx] + notesBlock + "\n\n" + out[idx:]
			} else {
				out = strings.Replace(out, VarTranscriptRecord, notesBlock+"\n\nTranscript:\n"+VarTranscriptRecord, 1)
			}
		}
		out = strings.ReplaceAll(out, VarTranscriptRecord, transcriptRecord)
	} else {
		if notesBlock != "" {
			out += "\n\n" + notesBlock
		}
		out += "\n\nTranscript:\n" + transcriptRecord
	}

	if focus := TemplateFocus(templateID); focus != "" {
		out += "\n\nTemplate focus — follow while preserving the exact JSON schema above:\n" + focus
	}
	if steer := strings.TrimSpace(instruction); steer != "" {
		out += "\n\nAdditional steering instructions — follow strictly while preserving the exact JSON schema above:\n" + steer
	}

	// The labels are the transcript's, not words for the summary: a
	// Chinese summary said 由 Me 负责 (11-15).
	return strings.TrimSpace(out) + "\n\n" + summarySpeakers + "\n\n" + OwnWordsRule
}
