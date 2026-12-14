package meeting

import (
	"slices"
	"strconv"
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
	// Plain file ASR has no speaker slots to remap. Keep its new words and
	// use only previous final turns that cover the entire new caption.
	if !slices.ContainsFunc(segments, func(s Segment) bool { return s.Speaker != "" }) {
		turns := labeledSystemTrack(live)
		for i := range turns {
			if !turns[i].Final {
				turns[i].Speaker = ""
			}
		}
		for i, s := range segments {
			segments[i].Speaker = coveringSpeaker(s.Start, s.End, turns)
		}
		return
	}
	votes := map[string]map[string]time.Duration{}
	totals := map[string]time.Duration{}
	for _, seg := range segments {
		if seg.End <= seg.Start || seg.Speaker == "" {
			continue
		}
		totals[seg.Speaker] += seg.End - seg.Start
		if votes[seg.Speaker] == nil {
			votes[seg.Speaker] = map[string]time.Duration{}
		}
		for _, row := range live {
			if row.Source != store.SegmentSystem || speakerNumber(row.Speaker) == 0 {
				continue
			}
			overlap := min(seg.End, time.Duration(row.EndMS)*time.Millisecond) - max(seg.Start, time.Duration(row.StartMS)*time.Millisecond)
			if overlap > 0 {
				votes[seg.Speaker][row.Speaker] += overlap
			}
		}
	}
	aliases := map[string]string{}
	claims := map[string]int{}
	for id, total := range totals {
		for old, overlap := range votes[id] {
			if overlap >= 500*time.Millisecond && overlap*5 >= total*4 && len(votes[id]) == 1 {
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
	if start < 0 || end-start < 500*time.Millisecond {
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
