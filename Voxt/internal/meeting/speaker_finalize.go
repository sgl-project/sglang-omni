package meeting

import (
	"cmp"
	"fmt"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

func mtdSpeaker(speaker string) string {
	trimmed := strings.TrimSpace(speaker)
	if trimmed == "" {
		return ""
	}
	lower := strings.ToLower(trimmed)
	if strings.HasPrefix(trimmed, "SPEAKER_") {
		if n, err := strconv.Atoi(trimmed[len("SPEAKER_"):]); err == nil && n >= 0 {
			return fmt.Sprintf("s%d", n+1)
		}
	}
	for _, prefix := range []string{"speaker_", "speaker-", "speaker "} {
		if strings.HasPrefix(lower, prefix) {
			if n, err := strconv.Atoi(lower[len(prefix):]); err == nil && n >= 0 {
				if n == 0 {
					n = 1
				}
				return fmt.Sprintf("s%d", n)
			}
		}
	}
	if strings.HasPrefix(lower, "s") && len(lower) > 1 {
		if n, err := strconv.Atoi(lower[1:]); err == nil && n > 0 {
			return fmt.Sprintf("s%d", n)
		}
		return ""
	}
	if n, err := strconv.Atoi(lower); err == nil && n >= 0 {
		if n == 0 {
			n = 1
		}
		return fmt.Sprintf("s%d", n)
	}
	if len(trimmed) == 1 {
		u := strings.ToUpper(trimmed)[0]
		if u >= 'A' && u <= 'Z' {
			return fmt.Sprintf("s%d", int(u-'A'+1))
		}
	}
	return ""
}

// mtdLabel is a global speaker in the prompt's own format (s2 -> S02), so
// the next chunk continues the numbers it sees.
func mtdLabel(speaker string) string {
	n, ok := strings.CutPrefix(speaker, "s")
	if !ok {
		return speaker
	}
	v, err := strconv.Atoi(n)
	if err != nil || v <= 0 {
		return speaker
	}
	return fmt.Sprintf("S%02d", v)
}

// An anchor S01 → s2 displaces S02, but does not prove S02 was the old s1.
func separateSpeakerAnchors(parts []asr.SpeakerSegment, anchors map[string]string, used map[string]bool) {
	if len(anchors) == 0 {
		return
	}
	claims := map[string]int{}
	for _, prior := range anchors {
		claims[prior]++
	}
	for _, part := range parts {
		used[mtdSpeaker(part.Speaker)] = true
	}
	next := 1
	for _, part := range parts {
		local := mtdSpeaker(part.Speaker)
		if local == "" {
			continue
		}
		if prior, ok := anchors[local]; ok {
			if prior != "" && claims[prior] <= 1 {
				continue
			}
		} else if claims[local] == 0 {
			continue
		}
		for used["s"+strconv.Itoa(next)] {
			next++
		}
		anchors[local] = "s" + strconv.Itoa(next)
		used[anchors[local]] = true
	}
}

// Even an unnamed voice can get its first name while retranscription runs.
func hasSystemSpeaker(rows []store.MeetingSegment) bool {
	return slices.ContainsFunc(rows, func(row store.MeetingSegment) bool {
		return row.Source == store.SegmentSystem && row.Speaker != ""
	})
}

// Keep the entire remote transcript, including unnamed rows, for echo removal.
func labeledSystemTrack(rows []store.MeetingSegment) []Segment {
	if !hasSystemSpeaker(rows) {
		return nil
	}
	var track []Segment
	for _, row := range rows {
		if row.Source == store.SegmentSystem {
			track = append(track, storeSegmentToMeeting(row))
		}
	}
	return track
}

const minSpeakerMatch = 500 * time.Millisecond

func speakerHandoff(track []Segment, right int) bool {
	if right <= 0 || right >= len(track) {
		return false
	}
	a, b := track[right-1], track[right]
	return a.End == b.Start && a.Speaker != b.Speaker &&
		speakerNumber(a.Speaker) != 0 && speakerNumber(b.Speaker) != 0 &&
		a.End-a.Start >= minSpeakerMatch && b.End-b.Start >= minSpeakerMatch
}

// keepLiveSpeakers anchors a final pass's independently numbered voices to the
// live timeline. An uncertain match gets a fresh anonymous ID, never a stale
// name that happened to use the same numeric MOSS label.
func keepLiveSpeakers(segments []Segment, source Source, live []store.MeetingSegment, names map[string]string) {
	if source != SourceSystem {
		return
	}
	highest := 0
	for _, row := range live {
		if row.Source == store.SegmentSystem {
			highest = max(highest, speakerNumber(row.Speaker))
		}
	}
	if highest == 0 && len(names) == 0 {
		return
	}
	turns := labeledSystemTrack(live)
	// Plain ASR supplies new words but no speaker slots. A pause commits
	// text before ASR Final, independently of speaker confirmation.
	if !slices.ContainsFunc(segments, func(s Segment) bool { return s.Speaker != "" }) {
		// Live captions split mid-sentence at eight seconds. Join only
		// touching intervals of the same voice in this scratch timeline.
		joined := turns[:0]
		for _, turn := range turns {
			if turn.End <= turn.Start || (!turn.Final && strings.TrimSpace(turn.Text) == "") {
				turn.Speaker = ""
			}
			n := len(joined)
			if n > 0 && joined[n-1].End == turn.Start && joined[n-1].Speaker == turn.Speaker && speakerNumber(turn.Speaker) != 0 {
				joined[n-1].End = turn.End
				continue
			}
			joined = append(joined, turn)
		}
		for i, s := range segments {
			segments[i].Speaker = coveringSpeaker(s.Start, s.End, joined)
		}
		return
	}
	changed, replay := speakerReplay(segments, turns)
	if !replay || changed.end != 0 {
		// Allocate fallback IDs in the original order, including earlier chunks.
		matchByDuration(segments, turns, names, highest)
	}
	if !replay {
		return
	}
	for i, s := range segments {
		if changed.end == 0 || s.mtdAudio.end < changed.start || s.mtdAudio.start > changed.end {
			segments[i].Speaker = turns[i].Speaker
		}
	}
}

func matchByDuration(segments, turns []Segment, names map[string]string, highest int) {
	// A reused MOSS number is not evidence for a name in another chunk.
	var global map[string]string
	if slices.ContainsFunc(segments, func(s Segment) bool { return s.mtdChunk != segments[0].mtdChunk }) {
		global = matchedSpeakers(segments, turns, nil)
	}
	anonymous := map[string]string{}
	for len(segments) > 0 {
		n := 1
		for n < len(segments) && segments[n].mtdChunk == segments[0].mtdChunk {
			n++
		}
		chunk := segments[:n]
		segments = segments[n:]
		aliases := matchedSpeakers(chunk, turns, global)
		for i, seg := range chunk {
			if seg.Speaker == "" {
				continue
			}
			if old := aliases[seg.Speaker]; old != "" {
				chunk[i].Speaker = old
				continue
			}
			// A prior pass may have dropped the last row bearing a saved name.
			for anonymous[seg.Speaker] == "" {
				highest++
				next := "s" + strconv.Itoa(highest)
				if _, reserved := names[next]; !reserved {
					anonymous[seg.Speaker] = next
				}
			}
			chunk[i].Speaker = anonymous[seg.Speaker]
		}
	}
}

type mtdWindow struct{ start, end time.Duration }

func (ch Chunk) mtdWindow(rate int) mtdWindow {
	return mtdWindow{
		start: time.Duration(ch.Start) * time.Second / time.Duration(rate),
		end:   time.Duration(ch.End) * time.Second / time.Duration(rate),
	}
}

// Overlapping turns vote against each other even on an identical replay.
// A single changed request also invalidates neighbors that heard its audio.
// Caption times alone cannot prove separation: hard cuts repeat one second.
func speakerReplay(segments, turns []Segment) (changed mtdWindow, ok bool) {
	if len(segments) != len(turns) {
		return changed, false
	}
	type voice struct {
		chunk int
		id    string
	}
	starts := map[time.Duration]bool{}
	forward, reverse := map[voice]string{}, map[voice]string{}
	supported := map[voice]bool{}
	validWindows := true
	for i, s := range segments {
		old := turns[i]
		// segmentToStore drops sub-millisecond fractions from decoder times.
		if !s.Final || !old.Final || strings.TrimSpace(s.Text) == "" || strings.TrimSpace(old.Text) == "" ||
			s.Start < 0 || old.End <= old.Start || starts[old.Start] ||
			s.Start.Truncate(time.Millisecond) != old.Start || s.End.Truncate(time.Millisecond) != old.End {
			return changed, false
		}
		starts[old.Start] = true
		if s.Speaker == "" && old.Speaker == "" {
			continue
		}
		if speakerNumber(s.Speaker) == 0 || speakerNumber(old.Speaker) == 0 {
			return changed, false
		}
		w := s.mtdAudio
		if w.start < 0 || s.Start < w.start || s.End > w.end {
			validWindows = false
		}
		if s.Text != old.Text {
			if !validWindows || changed.end != 0 && changed != w {
				return changed, false
			}
			changed = w
		}
		from, to := voice{s.mtdChunk, s.Speaker}, voice{s.mtdChunk, old.Speaker}
		if prior := forward[from]; prior != "" && prior != old.Speaker {
			return changed, false
		}
		if current := reverse[to]; current != "" && current != s.Speaker {
			return changed, false
		}
		forward[from], reverse[to] = old.Speaker, s.Speaker
		// Summing overlapping replies can count the same audio twice.
		if s.End-s.Start >= minSpeakerMatch {
			supported[from] = true
		}
	}
	return changed, len(supported) == len(forward) && (changed.end == 0 || validWindows)
}

// Count overlapping captions once per voice without changing the original handoffs.
func speakerVoteStarts(track []Segment) []time.Duration {
	order := make([]int, len(track))
	for i := range order {
		order[i] = i
	}
	slices.SortFunc(order, func(i, j int) int {
		return cmp.Compare(track[i].Start, track[j].Start)
	})
	starts := make([]time.Duration, len(track))
	covered := map[string]time.Duration{}
	for _, i := range order {
		s := track[i]
		starts[i] = max(s.Start, covered[s.Speaker])
		covered[s.Speaker] = max(covered[s.Speaker], s.End)
	}
	return starts
}

func matchedSpeakers(segments, turns []Segment, global map[string]string) map[string]string {
	finalStarts, oldStarts := speakerVoteStarts(segments), speakerVoteStarts(turns)
	votes := map[string]map[string]time.Duration{}
	totals := map[string]time.Duration{}
	for i, seg := range segments {
		if seg.End <= seg.Start || seg.Speaker == "" {
			continue
		}
		totals[seg.Speaker] += max(0, seg.End-finalStarts[i])
		if votes[seg.Speaker] == nil {
			votes[seg.Speaker] = map[string]time.Duration{}
		}
		for j, turn := range turns {
			overlap := min(seg.End, turn.End) - max(seg.Start, turn.Start)
			if overlap <= 0 || speakerNumber(turn.Speaker) == 0 {
				continue
			}
			// Ignore one frame of drift only where both passes show a clean
			// handoff. A gap, overlap or short reply is still a competing vote.
			if overlap <= speechFrame {
				if seg.Start < turn.Start && speakerHandoff(segments, i+1) && speakerHandoff(turns, j) {
					continue
				}
				if turn.Start < seg.Start && speakerHandoff(segments, i) && speakerHandoff(turns, j+1) {
					continue
				}
			}
			// Even a fully duplicated row must still expose a competing speaker.
			distinct := min(seg.End, turn.End) - max(finalStarts[i], oldStarts[j])
			votes[seg.Speaker][turn.Speaker] += max(0, distinct)
		}
	}
	aliases := map[string]string{}
	claims := map[string]int{}
	for id, total := range totals {
		for old, overlap := range votes[id] {
			// A long earlier turn must not outweigh mostly unknown audio here.
			corroborated := global[id] == old && overlap > total/2
			if overlap >= minSpeakerMatch && len(votes[id]) == 1 && (overlap*5 >= total*4 || corroborated) {
				aliases[id] = old
				claims[old]++
			}
		}
	}
	// Two new voices claiming one old name invalidate both matches.
	for id, old := range aliases {
		if claims[old] > 1 {
			delete(aliases, id)
		}
	}
	return aliases
}

// A turn boundary or overlapping voices leave the line anonymous.
func coveringSpeaker(start, end time.Duration, turns []Segment) string {
	if start < 0 || end-start < minSpeakerMatch {
		return ""
	}
	var label string
	for _, turn := range turns {
		if turn.End <= start || turn.Start >= end {
			continue
		}
		if label != "" || turn.Start > start || turn.End < end || speakerNumber(turn.Speaker) == 0 {
			return ""
		}
		label = turn.Speaker
	}
	return label
}

// A final turn can span several translated captions. Only insert whole turns in gaps.
func uncoveredTurns(live, final []Segment) []Segment {
	return slices.DeleteFunc(final, func(turn Segment) bool {
		start, end := turn.Start.Milliseconds(), turn.End.Milliseconds()
		return end <= start || slices.ContainsFunc(live, func(row Segment) bool {
			return row.Start.Milliseconds() < end && start < row.End.Milliseconds()
		})
	})
}

func missingSpeakerLabels(live []store.MeetingSegment, final []Segment) map[int]string {
	labels := map[int]string{}
	for _, row := range live {
		if row.Source != store.SegmentSystem || row.Speaker != "" {
			continue
		}
		start, end := time.Duration(row.StartMS)*time.Millisecond, time.Duration(row.EndMS)*time.Millisecond
		if label := coveringSpeaker(start, end, final); label != "" {
			labels[row.Idx] = label
		}
	}
	return labels
}
