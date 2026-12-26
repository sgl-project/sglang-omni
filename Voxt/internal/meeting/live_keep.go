package meeting

import (
	"context"
	"time"
)

// A kept stream (Live.KeepStream) that ended by itself is reopened after
// reopenFirst, doubling while new ones end before saying anything, up to
// reopenMax.
const (
	reopenFirst = time.Second
	reopenMax   = 30 * time.Second
)

// reopenKept opens the kept stream again from reopenAt on; until one is
// open, the audio is not recognised, but its time passes. True when a stream
// is open.
func (l *Live) reopenKept(ctx context.Context, pcm []byte) bool {
	if !l.Clock().Before(l.reopenAt) {
		if l.open(ctx) == nil {
			return true
		}
		l.backoff()
	}
	l.pass(pcm)
	return false
}

// lose lets go of a kept stream that ended by itself, its open sentence
// unsaid, and reopens it at a later Push.
func (l *Live) lose() {
	l.stream.Close()
	l.stream = nil
	l.committer.committed, l.committer.cumulative = "", ""
	l.liveSpeaker = ""
	l.reopen = true
	l.backoff()
}

// backoff sets when a kept stream is reopened next.
func (l *Live) backoff() {
	l.reopenAt = l.Clock().Add(min(reopenMax, reopenFirst<<min(l.ended, 5)))
	l.ended++
}

// pass lets the time of audio no stream got pass.
func (l *Live) pass(pcm []byte) {
	l.timeline += pcmDuration(pcm)
	l.Speech.Push(pcm)
}
