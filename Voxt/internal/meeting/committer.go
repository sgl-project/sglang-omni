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
	cumulative   string
	committed    string
	phraseStart  time.Duration
	captionLimit time.Duration
	frozen       bool
	// heardFrom: after a cut at punctuation (cut), the rest was heard from
	// here, before phraseStart; its segment starts here, or a speaker who
	// stopped right after the cut would lose it as words over silence.
	heardFrom time.Duration
	cut       bool
}

// start is where the uncommitted text was heard from.
func (c *Committer) start() time.Duration {
	if c.cut {
		return c.heardFrom
	}
	return c.phraseStart
}

// segment is the uncommitted text up to now. It starts where the last one
// ended, so pieces cut in a row keep their order and their time for echo
// checks; heardEarlier keeps the earlier speech window for unsaid.
func (c *Committer) segment(text string, now time.Duration, final bool) Segment {
	return Segment{Text: text, Start: c.phraseStart, End: now, Final: final, heardEarlier: c.phraseStart - c.start()}
}

// Partial records the latest cumulative hypothesis from EventPartial.
func (c *Committer) Partial(text string) {
	c.cumulative = text
}

// Live returns the text that is not committed yet (for overlay “speaking” line).
func (c *Committer) Live() string {
	tail := uncommittedSuffix(c.cumulative, c.committed)
	if !c.frozen || tail == "" || tail == strings.TrimSpace(c.cumulative) || strings.HasPrefix(strings.TrimSpace(c.cumulative), c.committed) {
		return tail
	}
	// After a pause the model may reword the end of a published sentence or
	// clause ("fifteen speakers." → "15 speakers."). Anchor on its last word,
	// unless that word came through as it was: then the tail is new words
	// ("go." → "go, don't go." keeps "don't go"), not a rewording.
	at := strings.LastIndexByte(c.committed, ' ') + 1
	last := c.committed[at:]
	kept := strings.HasPrefix(strings.TrimSpace(c.cumulative), c.committed[:at]+strings.TrimRight(last, ".,;:!?"))
	if len(last) > 1 && strings.ContainsAny(last[len(last)-1:], ".,;:!?") && !kept {
		first, rest, _ := strings.Cut(tail, " ")
		if strings.EqualFold(first, last) {
			return trimLeadPunct(rest)
		}
		second, rest, _ := strings.Cut(rest, " ")
		if !strings.ContainsAny(first, ".!?") && strings.EqualFold(second, last) {
			return trimLeadPunct(rest)
		}
	}
	return tail
}

// BeginPhrase marks the timeline start of the current uncommitted phrase.
func (c *Committer) BeginPhrase(at time.Duration) {
	c.phraseStart, c.cut = at, false
}

// Tick commits at a pause or at the segment limit (8 s outside presentations).
func (c *Committer) Tick(now, silence time.Duration) (Segment, bool) {
	tail := c.Live()
	if tail == "" {
		return Segment{}, false
	}
	phrase := now - c.phraseStart
	paused := silence >= silenceFinalizeLive || (phrase >= longPhraseLive && silence >= shortPauseLive)
	limit := c.captionLimit
	if limit == 0 {
		limit = maximumLiveSegment
	}
	if !paused && phrase < limit {
		return Segment{}, false
	}
	if c.captionLimit > 0 && silence < silenceFinalizeLive {
		// A caption ends at the last punctuation so far, not mid-clause, even at a
		// breath (a 12-15 trial cut "the first." off its sentence); the rest opens the next one.
		cum := strings.TrimSpace(c.cumulative)
		if cut := clauseEnd(tail); cut > 0 && strings.HasSuffix(cum, tail) {
			seg := c.segment(strings.TrimSpace(tail[:cut]), now, false)
			c.committed = cum[:len(cum)-len(tail)+cut]
			// The model may still reword the sentence just cut, as after a pause.
			c.frozen = true
			c.heardFrom, c.cut = c.start(), true
			c.phraseStart = now
			return seg, true
		}
		// No mark yet: wait for one, at most twice the limit (within the 8 s cap).
		if !paused && phrase < min(2*limit, max(limit, maximumLiveSegment)) {
			return Segment{}, false
		}
	}
	if !paused {
		// The speaker is mid-sentence: drop the full stop the model puts on every partial (#3987).
		tail = strings.TrimRight(tail, "。．.")
	}
	seg := c.segment(tail, now, false)
	c.committed = c.cumulative
	c.frozen = paused && c.captionLimit > 0
	c.phraseStart, c.cut = now, false
	return seg, true
}

// Final commits any tail left at EventFinal.
func (c *Committer) Final(text string, now time.Duration) (Segment, bool) {
	// The Final recognises the stream's audio again; worded differently, it
	// would repeat what the preview committed, so the preview's tail is left (#3983).
	if c.committed == "" || strings.HasPrefix(strings.TrimSpace(text), strings.TrimSpace(c.committed)) {
		c.cumulative = text
	}
	tail := c.Live()
	if tail == "" {
		return Segment{}, false
	}
	seg := c.segment(tail, now, true)
	c.committed = c.cumulative
	c.phraseStart, c.cut = now, false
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
	c.phraseStart, c.cut = end, false
	if tail == "" {
		return Segment{}, false
	}
	return Segment{Text: tail, Start: start, End: end}, true
}

// LiveAfterCommit returns the part of a live ASR preview that follows the
// text already committed on its track. The meeting card and the committer
// share it, so a final sentence never also shows as its own stale preview.
func LiveAfterCommit(committed, live string) string {
	return uncommittedSuffix(live, committed)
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
	return trimLeadPunct(cumulative[i+respelled(cumulative[i:], committed[i:]):])
}

// respelled is how much of tail only spells the committed words in rest
// again: the same letters and digits, with other spaces, marks or case
// ("SGLang," → "SG Lang."). 0 when tail goes another way, or on past them
// within a word; all of a tail that has not reached their end yet.
func respelled(tail, rest string) int {
	word := func(r rune) bool { return unicode.IsLetter(r) || unicode.IsDigit(r) }
	want := []rune(strings.ToLower(strings.Map(func(r rune) rune {
		if word(r) {
			return r
		}
		return -1
	}, rest)))
	if len(want) == 0 {
		return 0
	}
	for i, r := range tail {
		if !word(r) {
			if len(want) == 0 {
				return i
			}
			continue
		}
		if len(want) == 0 || unicode.ToLower(r) != want[0] {
			return 0
		}
		want = want[1:]
	}
	return len(tail) // all of tail so far respells rest
}

// clauseEnd is the offset just after s's last sentence end, else its last
// clause break; 0 when there is none before the end of s. ASCII marks count
// only before a space, so "3.5" and a partial's closing full stop do not,
// nor the full stop of an abbreviation ("Dr. Lee", "the U.S. market").
func clauseEnd(s string) int {
	var sentence, clause int
	for i, r := range s {
		end := i + utf8.RuneLen(r)
		if end >= len(s) {
			break
		}
		spaced := s[end] == ' '
		switch {
		case r == '.' && spaced && abbreviation(s[:i]):
		case strings.ContainsRune("。？！；", r), strings.ContainsRune(".?!;", r) && spaced:
			sentence = end
		case strings.ContainsRune("，、：", r), strings.ContainsRune(",:", r) && spaced:
			clause = end
		}
	}
	if sentence > 0 {
		return sentence
	}
	return clause
}

// abbreviation is whether the word that ends before a full stop is a
// single letter ("U.S", "J") or a title.
func abbreviation(before string) bool {
	word := before[strings.LastIndexAny(before, " .")+1:]
	if utf8.RuneCountInString(word) == 1 {
		return unicode.IsLetter([]rune(word)[0])
	}
	switch strings.ToLower(word) {
	case "dr", "mr", "mrs", "ms", "prof", "st", "vs":
		return true
	}
	return false
}

func trimLeadPunct(s string) string {
	return strings.TrimLeftFunc(s, func(r rune) bool {
		return unicode.IsSpace(r) || r == '。' || r == '，' || r == '、' || r == '.' || r == ','
	})
}
