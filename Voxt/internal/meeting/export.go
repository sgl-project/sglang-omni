package meeting

import (
	"fmt"
	"slices"
	"strings"
	"time"
)

// ExportSegment is one line in a meeting export (store segment or live segment).
type ExportSegment struct {
	Start       time.Duration
	Source      Source
	Speaker     string
	Text        string
	Translation string
}

// ExportTxt returns a plain-text export (Voxt 1.x joinedText with timestamps).
func ExportTxt(segs []ExportSegment, names map[string]string) string {
	var b strings.Builder
	named := exportNames(segs)
	for _, seg := range segs {
		line := exportLine(seg, named, names)
		if line == "" {
			continue
		}
		if b.Len() > 0 {
			b.WriteByte('\n')
		}
		b.WriteString(line)
	}
	return strings.TrimSpace(b.String())
}

// ExportMarkdown returns a Markdown transcript export.
func ExportMarkdown(title string, segs []ExportSegment, names map[string]string) string {
	var b strings.Builder
	title = strings.TrimSpace(title)
	if title != "" {
		fmt.Fprintf(&b, "# %s\n\n", title)
	}
	named := exportNames(segs)
	for _, seg := range segs {
		text := strings.TrimSpace(seg.Text)
		if text == "" {
			continue
		}
		if named {
			text = SpeakerLabel(seg.Speaker, names) + " " + text
		}
		fmt.Fprintf(&b, "**%s** %s\n\n", formatExportTime(seg.Start), text)
		if tr := strings.TrimSpace(seg.Translation); tr != "" {
			fmt.Fprintf(&b, "> %s\n\n", tr)
		}
	}
	return strings.TrimSpace(b.String())
}

// SummaryMarkdown is a meeting's summary as Markdown: its title, its body,
// its takeaways as a list and its to-dos as a checklist, under the headings
// takeaways and todos (in the app's language).
func SummaryMarkdown(s Summary, takeaways, todos string) string {
	var b strings.Builder
	if title := strings.TrimSpace(s.Title); title != "" {
		fmt.Fprintf(&b, "# %s\n\n", title)
	}
	if body := strings.TrimSpace(s.Body); body != "" {
		fmt.Fprintf(&b, "%s\n\n", body)
	}
	list := func(heading, mark string, items []string) {
		var lines []string
		for _, item := range items {
			if item = strings.TrimSpace(item); item != "" {
				lines = append(lines, mark+item)
			}
		}
		if len(lines) > 0 {
			fmt.Fprintf(&b, "## %s\n\n%s\n\n", heading, strings.Join(lines, "\n"))
		}
	}
	list(takeaways, "- ", s.Takeaways)
	list(todos, "- [ ] ", s.Todos)
	return strings.TrimSpace(b.String())
}

func exportNames(segs []ExportSegment) bool {
	return slices.ContainsFunc(segs, func(s ExportSegment) bool { return Others(s.Source, s.Speaker, s.Text) })
}

func exportLine(seg ExportSegment, named bool, names map[string]string) string {
	text := strings.TrimSpace(seg.Text)
	if text == "" {
		return ""
	}
	if named {
		text = SpeakerLabel(seg.Speaker, names) + " " + text
	}
	lines := []string{formatExportTime(seg.Start) + " " + text}
	if tr := strings.TrimSpace(seg.Translation); tr != "" {
		lines = append(lines, "   -> "+tr)
	}
	return strings.Join(lines, "\n")
}

func formatExportTime(d time.Duration) string {
	if d < 0 {
		d = 0
	}
	sec := int(d.Round(time.Second).Seconds())
	h := sec / 3600
	m := (sec % 3600) / 60
	s := sec % 60
	if h > 0 {
		return fmt.Sprintf("%02d:%02d:%02d", h, m, s)
	}
	return fmt.Sprintf("%02d:%02d", m, s)
}

// SegmentsForExport maps live segments to export rows.
func SegmentsForExport(segs []Segment) []ExportSegment {
	out := make([]ExportSegment, 0, len(segs))
	for _, s := range segs {
		out = append(out, ExportSegment{
			Start:       s.Start,
			Source:      s.Source,
			Speaker:     s.confirmedSpeaker(),
			Text:        s.Text,
			Translation: s.Translation,
		})
	}
	return out
}
