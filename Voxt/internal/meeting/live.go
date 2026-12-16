package meeting

import (
	"context"
	"errors"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

const (
	maxStreamLiveAge  = 10 * time.Minute
	stalePartialLive  = 30 * time.Second
	phraseStartHold   = 2 * time.Second
	defaultLiveRateHz = 16000
)

// Live runs one meeting track's streaming ASR with Committer and stream rotation (design C1 §4.7).
type Live struct {
	Clock    func() time.Time
	Streamer asr.Streamer
	Req      asr.StreamRequest
	Speech   *Speech
	Source   Source
	OnCommit func(Segment)
	// OnPiece gets the stream's final text as lines, the way dictation
	// gets a long recording's (asr.EventPiece): each piece's new text over
	// the audio it covers, then the rest when the stream ends. A stream
	// that ends without its rest (it looped) leaves a gap.
	OnPiece func(Segment)
	// LangNow, when set, is the meeting's spoken language now: a change
	// mid-meeting reopens the stream with it at the next commit point.
	LangNow func() string
	// langChanged: LangNow changed; the next stream opens without the
	// language the last one heard.
	langChanged bool
	// OnOpen gets the language hint of each stream opened ("" detects).
	OnOpen func(lang string)
	// PieceCommits: captions commit at stream pieces, not at pauses
	// (TrackASR.SentencePieces). Partials re-recognise the whole open
	// sentence and may reword it, so committing at pauses could repeat text.
	PieceCommits bool
	// KeepStream: never reopen the stream for age or stale partials (a
	// merged stream, which voxtnew-ane cuts into sentences itself), only
	// once it ended by itself (voxtnew-ane exited).
	KeepStream bool
	// ReopenEnded: a stream that ended by itself is opened again, after a
	// growing wait when it ended right after it opened (captions only).
	ReopenEnded bool
	// LimitNow, when set, is the caption phrase limit now (0: no captions),
	// read at each chunk: captions turn on and off mid-meeting.
	LimitNow func() time.Duration

	committer   Committer
	stream      asr.Stream
	streamOpen  time.Time
	timeline    time.Duration
	lastPartial time.Time
	gotPartial  bool
	rotateDue   bool
	wasSpeaking bool
	// lang is the language the last Final heard, for the next stream when
	// Req has no hint: its live text then stays in the meeting's language (#3981).
	lang string
	// reopen: a rotation's Open failed, or a kept stream ended; a Push from
	// reopenAt on tries again. ended counts kept streams that ended in a row
	// without saying anything.
	reopen   bool
	reopenAt time.Time
	ended    int
	// streamAt is where the stream starts on the track; pieceText and
	// pieceEnd are its pieces' text so far and where they end.
	streamAt  time.Duration
	pieceText string
	pieceEnd  time.Duration
	// liveSpeaker is the speaker of the open sentence, from the latest
	// stereo partial ("": unknown).
	liveSpeaker string
	// channels: which channels of a stereo stream carry audio (SetChannels); nil: both.
	channels *[2]bool
}

// SetChannels tells the stereo stream which channels carry audio
// (asr.ChannelSetter); a reopened stream is told again.
func (l *Live) SetChannels(mic, system bool) {
	l.channels = &[2]bool{mic, system}
	l.tellChannels()
}

func (l *Live) tellChannels() {
	if cs, ok := l.stream.(asr.ChannelSetter); ok && l.channels != nil {
		_ = cs.SetChannels(l.channels[0], l.channels[1])
	}
}

// Open starts the first recognition stream.
func (l *Live) Open(ctx context.Context) error {
	if l.Clock == nil {
		l.Clock = time.Now
	}
	if l.Speech == nil {
		l.Speech = NewSpeech(l.sampleRate(), nil)
	}
	if err := l.open(ctx); err != nil {
		return err
	}
	l.committer.BeginPhrase(0)
	return nil
}

// open opens a stream with Req, its language hint else the one the last
// Final heard.
func (l *Live) open(ctx context.Context) error {
	req := l.Req
	if l.langChanged { // the user's new choice, not what the old stream heard
		l.lang, l.langChanged = "", false
	}
	if req.Lang == "" {
		req.Lang = l.lang
	}
	st, err := l.Streamer.Open(ctx, req)
	l.reopen = err != nil
	if err != nil {
		return err
	}
	l.stream, l.streamOpen = st, l.Clock()
	if l.OnOpen != nil {
		l.OnOpen(req.Lang)
	}
	l.streamAt, l.pieceText, l.pieceEnd = l.timeline, "", l.timeline
	l.gotPartial, l.lastPartial, l.rotateDue = false, time.Time{}, false
	l.tellChannels()
	return nil
}

// Push sends PCM, drains ASR events, and may commit segments or rotate the stream.
func (l *Live) Push(ctx context.Context, pcm []byte) error { return l.push(ctx, pcm, pcm) }

// PushStereo sends stereo audio to a stereo stream (asr Stereo). mono is
// the mix; the speech detector and the timeline use it.
func (l *Live) PushStereo(ctx context.Context, stereo, mono []byte) error {
	return l.push(ctx, stereo, mono)
}

func (l *Live) push(ctx context.Context, send, pcm []byte) error {
	if l.LimitNow != nil {
		l.committer.captionLimit = l.LimitNow()
		l.ReopenEnded = l.committer.captionLimit > 0
	}
	// Before any reopen below: a stream down when the language changed
	// reopens in the new one.
	if l.LangNow != nil {
		if lang := l.LangNow(); lang != l.Req.Lang {
			l.Req.Lang = lang
			l.rotateDue, l.langChanged = true, true
		}
	}
	if l.stream == nil {
		if !l.reopen {
			return nil
		}
		// Captions wait between failed reopens too, and the audio's time passes.
		if l.KeepStream || l.ReopenEnded || l.Clock().Before(l.reopenAt) {
			if !l.reopenKept(ctx, pcm) { // live_keep.go
				return nil
			}
		} else if err := l.open(ctx); err != nil {
			return err
		}
	}
	if err := l.stream.Send(send); err != nil {
		if l.KeepStream { // its process is gone
			l.lose()
			l.pass(pcm)
			return nil
		}
		// An ended stream refuses every later Send; without a new one the
		// track hears nothing for the rest of the meeting. A Send that only
		// failed this time keeps its stream. One that ended right after it
		// opened (a service that accepts, then closes) is reopened after a
		// growing wait, not at the next chunk.
		if l.ReopenEnded && l.drainEvents() {
			if l.Clock().Sub(l.streamOpen) < reopenFirst {
				l.lose()
				l.pass(pcm)
				return err
			}
			rerr := l.rotate(ctx, true, true)
			l.pass(pcm) // no stream heard this chunk; its time passes
			return errors.Join(err, rerr)
		}
		return err
	}
	prevTimeline := l.timeline
	l.timeline += pcmDuration(pcm)
	if l.drainEvents() && l.KeepStream {
		l.lose()
	}
	speaking, silence := l.Speech.Push(pcm)
	if l.committer.Live() == "" {
		if speaking && !l.wasSpeaking {
			// Follow the onset of the latest speech run so repeated no-text
			// VAD blips (typing, music) do not pin phraseStart at the first one.
			l.committer.BeginPhrase(max(prevTimeline, l.committer.phraseStart))
		} else if !speaking && (!l.Speech.SpokeSince(l.committer.phraseStart) || silence >= phraseStartHold) {
			// Nothing said since the last commit, or a VAD-positive blip (cough,
			// laugh, click) produced no partial within phraseStartHold: advance
			// phraseStart past the silence so a later reply keeps its real start
			// time (11-15) instead of pinning at the blip or triggering an early
			// 8 s cut. Keep phraseStart briefly while a slower model's partial is
			// still in flight.
			l.committer.BeginPhrase(l.timeline)
		}
	}
	l.wasSpeaking = speaking
	if tail := l.committer.Live(); collapseLoops(tail) != tail {
		// The model loops (#3981): commit the text once and restart it, so the
		// loop does not run on into the next segments.
		if seg, ok := l.committer.Tick(l.timeline, silenceFinalizeLive); ok {
			l.emit(seg)
		}
		return l.rotate(ctx, true, false)
	}
	if !l.KeepStream && l.stalePartial(speaking) {
		return l.rotate(ctx, true, true)
	}
	if !l.KeepStream && l.Clock().Sub(l.streamOpen) >= maxStreamLiveAge {
		l.rotateDue = true
	}
	if !l.PieceCommits {
		if seg, ok := l.committer.Tick(l.timeline, silence); ok {
			l.emit(seg)
		}
	}
	if l.rotateDue {
		return l.rotate(ctx, false, true)
	}
	return nil
}

// Finish ends the live track: Finish the stream and commit any tail.
func (l *Live) Finish(ctx context.Context) error {
	if l.stream == nil {
		return nil
	}
	err := l.finishStream(l.stream, true)
	l.stream = nil
	return err
}

// finishStream ends st; commit false keeps its Final's text out (a looping
// stream's Final repeats what was committed), but not its language.
func (l *Live) finishStream(st asr.Stream, commit bool) error {
	_ = st.Finish()
	for ev := range st.Events() {
		switch ev.Kind {
		case asr.EventPartial:
			l.committer.Partial(ev.Text)
		case asr.EventPiece:
			l.piece(ev.Text, l.streamAt+ev.Result.Duration, ev.Result.Segments)
		case asr.EventFinal:
			if ev.Result.Lang != "" {
				l.lang = ev.Result.Lang
			}
			if !commit {
				continue
			}
			l.piece(ev.Text, l.timeline, nil)
			if seg, ok := l.committer.Final(ev.Text, l.timeline); ok {
				l.emit(seg)
			}
		case asr.EventError:
			return ev.Err
		}
	}
	return nil
}

// rotate finishes the stream, then opens the next one with the language
// its Final heard (Push is blocked meanwhile: no audio is lost; a failed
// Open is retried at the next Push).
func (l *Live) rotate(ctx context.Context, immediate, commitFinal bool) error {
	old := l.stream
	if old == nil {
		return nil
	}
	ferr := l.finishStream(old, commitFinal)
	l.stream = nil
	// The new stream's text starts from scratch; none of it is committed yet.
	l.committer.committed, l.committer.cumulative = "", ""
	if err := l.open(ctx); err != nil {
		return err
	}
	if ferr != nil && !immediate {
		return ferr
	}
	return nil
}

// drainEvents handles the stream's events so far; true when it ended by
// itself (an error, or the process exited).
func (l *Live) drainEvents() bool {
	for {
		select {
		case ev, ok := <-l.stream.Events():
			if !ok {
				return true
			}
			switch ev.Kind {
			case asr.EventPartial:
				l.committer.Partial(ev.Text)
				if len(ev.Result.Segments) > 0 {
					l.liveSpeaker = ev.Result.Segments[0].Speaker
				}
				l.lastPartial = l.Clock()
				l.gotPartial = true
				l.ended = 0
			case asr.EventPiece:
				l.piece(ev.Text, l.streamAt+ev.Result.Duration, ev.Result.Segments)
				l.ended = 0
			case asr.EventFinal, asr.EventError:
				return true
			}
		default:
			return false
		}
	}
}

func (l *Live) stalePartial(speaking bool) bool {
	if !speaking {
		return false
	}
	if l.gotPartial && l.Clock().Sub(l.lastPartial) < stalePartialLive {
		return false
	}
	if !l.gotPartial && l.Clock().Sub(l.streamOpen) < stalePartialLive {
		return false
	}
	return true
}

// silenceWordsMax is the longest text taken for the model's words for silence.
const silenceWordsMax = 12

// unsaid says whether seg's words are the model's for silence ("在" on a
// quiet system track, 11-15, or fabricated credits/gibberish on noise,
// #4683): no speech since the phrase began, nothing was said. With
// energy-only fallback, longer text stays so a missed quiet speaker is not
// dropped.
func (l *Live) unsaid(seg Segment) bool {
	return l.Speech != nil && !l.Speech.SpokeSince(seg.Start-seg.heardEarlier) && (l.Speech.HasModel() || len([]rune(strings.TrimSpace(seg.Text))) <= silenceWordsMax)
}

func (l *Live) emit(seg Segment) {
	if l.unsaid(seg) {
		return
	}
	if seg.Source == "" {
		seg.Source = l.Source
	}
	if l.OnCommit != nil {
		l.OnCommit(seg)
	}
}

// piece hands OnPiece the text after the pieces so far, from where they
// end to end; nothing when the text no longer starts with theirs. Words
// over silence (unsaid) go as an empty piece: the audio is done, no line.
// A stereo piece carries its speaker; a "me" piece gets Source SourceMic.
func (l *Live) piece(text string, end time.Duration, speakers []asr.SpeakerSegment) {
	rest, ok := strings.CutPrefix(text, l.pieceText)
	if !ok || end < l.pieceEnd {
		return
	}
	seg := Segment{Source: l.Source, Start: l.pieceEnd, End: end, Text: strings.TrimSpace(rest), Final: true}
	if len(speakers) > 0 {
		seg.Speaker = speakers[0].Speaker
		if seg.Speaker == "me" {
			seg.Source = SourceMic
		}
	}
	if l.unsaid(seg) {
		seg.Text = ""
	}
	l.pieceText, l.pieceEnd = text, end
	if l.PieceCommits {
		if line, ok := l.committer.Piece(text, seg.Start, end); ok {
			line.Source, line.Speaker = seg.Source, seg.Speaker
			l.emit(line)
		}
	}
	if l.OnPiece != nil {
		l.OnPiece(seg)
	}
}

func (l *Live) LiveText() string {
	if l.Speech != nil && !l.Speech.SpokeSince(l.committer.start()) {
		return ""
	}
	return l.committer.Live()
}

// LiveSpeaker is the speaker of the live text ("me", "s1"…; "": unknown).
func (l *Live) LiveSpeaker() string { return l.liveSpeaker }

func (l *Live) sampleRate() int {
	if l.Req.SampleRate > 0 {
		return l.Req.SampleRate
	}
	return defaultLiveRateHz
}

// spoke is when its speech detector last heard speech (-1: never).
func (l *Live) spoke() time.Duration {
	if l.Speech == nil || !l.Speech.hasSpeech {
		return -1
	}
	return l.Speech.lastSpeech
}
