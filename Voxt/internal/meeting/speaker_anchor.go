package meeting

import (
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

// labeledLine uses recording time, not the current request's clock.
type labeledLine struct {
	words      []string
	speaker    string
	start, end time.Duration
}

// anchorSpeakers maps a chunk's labels to the earlier chunks' speakers.
// The model numbers the voices it hears from scratch, so a line it
// repeated from the previous chunk's audio (ending at or before covered)
// names the same voice under whatever number this chunk gave it.
func anchorSpeakers(parts []asr.SpeakerSegment, offset, covered time.Duration, tail []labeledLine) map[string]string {
	if offset >= covered || len(tail) == 0 {
		return nil
	}
	anchors := map[string]string{}
	for _, part := range parts {
		local := mtdSpeaker(part.Speaker)
		if local == "" || part.End <= max(0, part.Start) || part.End > covered-offset {
			continue
		}
		words := echoWords(part.Text)
		if len(words) < 2 {
			continue // a one-word line anchors nothing: too many voices say it
		}
		start, end := offset+max(0, part.Start), offset+part.End
		for _, line := range tail {
			// A common phrase elsewhere in the transcript is not a repeat.
			if min(end, line.end) <= max(start, line.start) {
				continue
			}
			if line.speaker == "" || len(line.words) < 2 || !sameWords(line.words, words) {
				continue
			}
			if prior, ok := anchors[local]; ok && prior != line.speaker {
				anchors[local] = "" // Conflicting repeats cannot identify this voice.
				break
			}
			anchors[local] = line.speaker
		}
	}
	return anchors
}

// sameWords says two lines match: equal, or the shorter a prefix of the
// longer (a cut can clip the repeated line).
func sameWords(a, b []string) bool {
	for i := 0; i < len(a) && i < len(b); i++ {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// Without transcript carry, a fresh S01 is local to its request. Mark
// reused numbers without overlap evidence as conflicts so even an encoder
// failure or withdrawn consent cannot silently join unrelated speakers.
func isolateWindowSpeakers(parts []asr.SpeakerSegment, anchors map[string]string, used map[string]bool) map[string]string {
	for _, part := range parts {
		id := mtdSpeaker(part.Speaker)
		if _, anchored := anchors[id]; id != "" && used[id] && !anchored {
			if anchors == nil {
				anchors = make(map[string]string)
			}
			anchors[id] = ""
		}
	}
	return anchors
}
