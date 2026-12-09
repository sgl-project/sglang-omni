package vad

import "encoding/binary"

// PieceEnd is where the next piece of a long recording ends, in samples
// from the start of pcm (PCM16, the audio not yet recognised): the middle
// of the longest pause of at least pauseMin between lo and hi into it
// (speech: the speech heard there, from lo on; all of it when unknown),
// else, once pcm reaches hi, the quietest window there. False: wait for
// more audio. Dictation cuts a live recording with it, and a meeting's
// final pass a track.
func PieceEnd(pcm []byte, speech []Segment, lo, hi, pauseMin, window int) (int, bool) {
	total := len(pcm) / 2
	to := min(total, hi)
	if to <= lo {
		return 0, false
	}
	if at, ok := LongestPause(speech, to-lo, pauseMin, to == total); ok {
		return lo + at, true
	}
	if total < hi {
		return 0, false
	}
	return Quietest(pcm, lo, hi, window), true
}

// Quietest is the middle of the quietest window samples of PCM16 pcm
// between samples from and to.
func Quietest(pcm []byte, from, to, window int) int {
	window = max(min(window, to-from), 1)
	sample := func(i int) float64 {
		return float64(int16(binary.LittleEndian.Uint16(pcm[i*2:]))) / 32768
	}
	var sum float64
	for i := from; i < from+window; i++ {
		sum += sample(i) * sample(i)
	}
	best, bestAt := sum, 0
	for off := 1; off <= to-from-window; off++ {
		leaving, entering := sample(from+off-1), sample(from+off+window-1)
		sum += entering*entering - leaving*leaving
		if sum < best {
			best, bestAt = sum, off
		}
	}
	return from + bestAt + window/2
}
