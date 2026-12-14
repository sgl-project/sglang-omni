package meeting

import (
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// Keep the entire remote transcript, including unnamed rows, for echo removal.
func labeledSystemTrack(rows []store.MeetingSegment) []Segment {
	if !slices.ContainsFunc(rows, func(row store.MeetingSegment) bool {
		return row.Source == store.SegmentSystem && row.Speaker != ""
	}) {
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
	votes := map[string]map[string]time.Duration{}
	totals := map[string]time.Duration{}
	for i, seg := range segments {
		if seg.End <= seg.Start || seg.Speaker == "" {
			continue
		}
		totals[seg.Speaker] += seg.End - seg.Start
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
			votes[seg.Speaker][turn.Speaker] += overlap
		}
	}
	aliases := map[string]string{}
	claims := map[string]int{}
	for id, total := range totals {
		for old, overlap := range votes[id] {
			if overlap >= minSpeakerMatch && overlap*5 >= total*4 && len(votes[id]) == 1 {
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
	for i := range segments {
		id := segments[i].Speaker
		if id == "" {
			continue
		}
		if aliases[id] == "" {
			// A prior pass may have dropped the last row bearing a saved name.
			for {
				highest++
				next := "s" + strconv.Itoa(highest)
				if _, reserved := names[next]; !reserved {
					aliases[id] = next
					break
				}
			}
		}
		segments[i].Speaker = aliases[id]
	}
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
