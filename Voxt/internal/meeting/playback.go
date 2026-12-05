package meeting

import (
	"os"
	"path/filepath"
	"time"
)

// PlaybackSegment is one sentence for playback highlight and seek.
type PlaybackSegment struct {
	Idx     int
	StartMS int64
	EndMS   int64
}

// SegmentIndexAt returns the idx of the segment playing at pos, or -1.
// When pos sits in a gap between sentences, the latest started segment wins.
func SegmentIndexAt(segs []PlaybackSegment, pos time.Duration) int {
	if len(segs) == 0 {
		return -1
	}
	ms := pos.Milliseconds()
	best := -1
	var bestStart int64 = -1
	for _, s := range segs {
		if s.StartMS <= ms && ms < s.EndMS {
			return s.Idx
		}
		if s.StartMS <= ms && s.StartMS >= bestStart {
			bestStart = s.StartMS
			best = s.Idx
		}
	}
	return best
}

// AudioFolderReady reports whether a meeting's audio folder still has at
// least one non-empty track (Audio is the folder name under meetings/).
func AudioFolderReady(meetingsDir, folder string) bool {
	return folder != "" && len(TrackPaths(filepath.Join(meetingsDir, folder))) > 0
}

// TrackPaths lists the non-empty tracks under a meeting audio dir: each
// one's .m4a once compressed, else its .wav.
func TrackPaths(dir string) []string {
	var out []string
	for _, src := range trackSources {
		p := trackPath(dir, src)
		if st, err := os.Stat(p); err == nil && st.Size() > wavHeader {
			out = append(out, p)
		}
	}
	return out
}

// FormatPlaybackTime formats a timeline offset like export timestamps.
func FormatPlaybackTime(d time.Duration) string { return formatExportTime(d) }
