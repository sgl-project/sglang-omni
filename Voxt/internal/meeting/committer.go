package meeting

import (
	"strings"
	"time"
	"unicode"
	"unicode/utf8"
)

const (
	silenceFinalizeLive = 750 * time.Millisecond
	// A phrase this long ends at a breath-length pause, so the 8 s cap rarely cuts mid-sentence (#3987).
	longPhraseLive     = 4 * time.Second
	shortPauseLive     = 300 * time.Millisecond
	maximumLiveSegment = 8 * time.Second
)

// Committer turns streaming partial ASR text into sentence commits (Voxt 1.x live rules).
type Committer struct {
	cumulative  string
	committed   string
	phraseStart time.Duration
}

// Partial records the latest cumulative hypothesis from EventPartial.
func (c *Committer) Partial(text string) {
	c.cumulative = text
}

// Live returns the text that is not committed yet (for overlay “speaking” line).
func (c *Committer) Live() string {
	return uncommittedSuffix(c.cumulative, c.committed)
}

// BeginPhrase marks the timeline start of the current uncommitted phrase.
func (c *Committer) BeginPhrase(at time.Duration) {
	c.phraseStart = at
}

// Tick commits at a pause (0.75 s, or 0.3 s once the phrase passes 4 s) or when the phrase hits 8 s.
func (c *Committer) Tick(now, silence time.Duration) (Segment, bool) {
	tail := uncommittedSuffix(c.cumulative, c.committed)
	if tail == "" {
		return Segment{}, false
	}
	phrase := now - c.phraseStart
	paused := silence >= silenceFinalizeLive || (phrase >= longPhraseLive && silence >= shortPauseLive)
	if !paused && phrase < maximumLiveSegment {
		return Segment{}, false
	}
	if !paused {
		// The speaker is mid-sentence: drop the full stop the model puts on every partial (#3987).
		tail = strings.TrimRight(tail, "。．.")
	}
	seg := Segment{
		Text:  tail,
		Start: c.phraseStart,
		End:   now,
		Final: false,
	}
	c.committed = c.cumulative
	c.phraseStart = now
	return seg, true
}

// Final commits any tail left at EventFinal.
func (c *Committer) Final(text string, now time.Duration) (Segment, bool) {
	// The Final recognises the stream's audio again; worded differently, it
	// would repeat what the preview committed, so the preview's tail is left (#3983).
	if c.committed == "" || strings.HasPrefix(strings.TrimSpace(text), strings.TrimSpace(c.committed)) {
		c.cumulative = text
	}
	tail := uncommittedSuffix(c.cumulative, c.committed)
	if tail == "" {
		return Segment{}, false
	}
	seg := Segment{
		Text:  tail,
		Start: c.phraseStart,
		End:   now,
		Final: true,
	}
	c.committed = c.cumulative
	c.phraseStart = now
	return seg, true
}

// Piece commits the sentences a stream ended (asr.EventPiece). text holds all
// sentences so far; the returned line is the new part, over [start, end).
func (c *Committer) Piece(text string, start, end time.Duration) (Segment, bool) {
	tail := uncommittedSuffix(text, c.committed)
	c.committed = text
	if !strings.HasPrefix(strings.TrimSpace(c.cumulative), strings.TrimSpace(text)) {
		c.cumulative = text
	}
	c.phraseStart = end
	if tail == "" {
		return Segment{}, false
	}
	return Segment{Text: tail, Start: start, End: end}, true
}

// uncommittedSuffix is the tail of cumulative that was not committed yet.
func uncommittedSuffix(cumulative, committed string) string {
	cumulative = strings.TrimSpace(cumulative)
	if cumulative == "" {
		return ""
	}
	if committed == "" {
		return cumulative
	}
	// The model may revise the committed tail after a pause (#3431): emit only
	// what follows the longest shared prefix, so the sentence is not repeated.
	i := 0
	for i < len(committed) && i < len(cumulative) && committed[i] == cumulative[i] {
		i++
	}
	for i > 0 && i < len(cumulative) && !utf8.RuneStart(cumulative[i]) {
		i--
	}
	return trimLeadPunct(cumulative[i:])
}

func trimLeadPunct(s string) string {
	return strings.TrimLeftFunc(s, func(r rune) bool {
		return unicode.IsSpace(r) || r == '。' || r == '，' || r == '、' || r == '.' || r == ','
	})
}
