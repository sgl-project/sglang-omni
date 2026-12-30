// Package ane recognises speech with Cohere Transcribe 2 on the Apple
// Neural Engine: voxtnew-ane (helper/README.md), fed frames on its standard
// input and answering in JSON lines (helper/Sources/VoxtNewANEKit/ANEWire.swift).
// One process serves every open stream; it starts at the first Open and
// stops once it has had no stream for Engine.Idle.
//
// Imports: asr.
package ane

import (
	"bufio"
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"os/exec"
	"strings"
	"sync"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

const provider = "ane"

// BinName is the executable name; it sits beside voxtnew-helper.
const BinName = "voxtnew-ane"

// Engine runs voxtnew-ane at Bin on the Core ML models in Dir.
type Engine struct {
	Bin, Dir string
	// VAD is the folder of the Silero weights; "": speech is detected by energy.
	VAD string
	// Diar is the folder of the Nemotron 3 diarization model. It is used only
	// when VAD is set; pieces of a stereo stream then carry speaker labels.
	Diar string
	// Idle is how long the process stays up with no stream; 0: until Close.
	Idle time.Duration
	// Log receives the standard error of the process, such as stream stats.
	Log func(string)

	mu       sync.Mutex
	p        *proc
	stop     *time.Timer
	hold     bool
	meetings map[string]*speakers // by StreamRequest.Speakers
}

// speakers numbers one meeting's speakers across its streams. The process
// keeps them from one stream to the next; a new process numbers from 1
// again, so its numbers go on after base.
type speakers struct {
	key  string
	mu   sync.Mutex
	p    *proc
	base int          // the speakers numbered on earlier processes
	seen int          // the highest number a piece gave so far
	said map[int]bool // the numbers pieces gave
}

// label is the name of speaker k (0-based, as the process numbers them). A
// partial's speaker no piece has named yet is a preview, "~2" for s2.
func (s *speakers) label(k int, piece bool) string {
	if s == nil {
		return fmt.Sprintf("s%d", k+1)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	n := s.base + k + 1
	if piece {
		s.seen = max(s.seen, n)
		if s.said == nil {
			s.said = map[int]bool{}
		}
		s.said[n] = true
	} else if !s.said[n] {
		return fmt.Sprintf("~%d", n)
	}
	return fmt.Sprintf("s%d", n)
}

// meetingSpeakers is key's numbering on p (e.mu held).
func (e *Engine) meetingSpeakers(key string, p *proc) *speakers {
	if key == "" {
		return nil
	}
	if e.meetings == nil {
		e.meetings = map[string]*speakers{}
	}
	s := e.meetings[key]
	if s == nil {
		s = &speakers{key: key, p: p}
		e.meetings[key] = s
	}
	s.mu.Lock()
	if s.p != p {
		s.base, s.p = s.seen, p
	}
	s.mu.Unlock()
	return s
}

// Hold keeps the process up while no stream is open (on), so a paused
// meeting's speakers stay in it. Off lets it stop after Idle again and
// forgets the meetings' speakers.
func (e *Engine) Hold(on bool) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.hold = on
	if on {
		if e.stop != nil {
			e.stop.Stop()
		}
		return
	}
	e.meetings = nil
	if e.p != nil {
		e.idleLocked(e.p)
	}
}

// Caps: streaming and file transcription; no prompt or hints.
func (e *Engine) Caps() asr.Caps { return asr.Caps{Stream: true, File: true} }

// Pieces is how the final pass cuts audio the live streams did not cover.
// Each chunk runs as its own stream, committing sentences of at most 10 s.
func (e *Engine) Pieces(asr.PieceTuning) (asr.Pieces, bool) {
	return asr.Pieces{Min: 20 * time.Second, Max: 45 * time.Second, PauseMin: 300 * time.Millisecond, Window: 100 * time.Millisecond}, true
}

// Start starts the process and waits until its models are loaded: the
// first load after a new build compiles them for the Neural Engine (about a
// minute for 2B); later ones read Core ML's cache in about a second.
func (e *Engine) Start(ctx context.Context) error {
	e.mu.Lock()
	p, err := e.running()
	if err == nil {
		e.idleLocked(p)
	}
	e.mu.Unlock()
	if err != nil {
		return err
	}
	return p.wait(ctx)
}

// Close stops the process; its open streams end with an error.
func (e *Engine) Close() {
	e.mu.Lock()
	p := e.p
	e.p = nil
	e.mu.Unlock()
	if p != nil {
		p.close()
	}
}

// running is the process, started when there is none or it ended (e.mu held).
func (e *Engine) running() (*proc, error) {
	if e.p != nil && e.p.deadErr() == nil {
		return e.p, nil
	}
	p, err := startProc(e.Bin, e.args(), e.Log)
	if err != nil {
		return nil, err
	}
	p.onEmpty = func() { e.idle(p) }
	e.p = p
	return p, nil
}

// idle arms the stop of p after Idle, when it has no stream.
func (e *Engine) idle(p *proc) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.idleLocked(p)
}

func (e *Engine) idleLocked(p *proc) {
	if e.Idle <= 0 || e.hold || e.p != p || p.open() > 0 {
		return
	}
	if e.stop != nil {
		e.stop.Stop()
	}
	e.stop = time.AfterFunc(e.Idle, func() {
		e.mu.Lock()
		if e.hold || e.p != p || p.open() > 0 {
			e.mu.Unlock()
			return
		}
		e.p = nil
		e.mu.Unlock()
		p.close()
	})
}

// Open starts a stream; it waits for the models when the process is
// still loading them.
func (e *Engine) Open(ctx context.Context, req asr.StreamRequest) (asr.Stream, error) {
	return e.open(ctx, req, false)
}

// Stereo opens both meeting tracks as one stream. Send takes aligned
// PCM16LE stereo: microphone left, system audio right. The process
// recognises the mix. When Diar is set, each piece has a speaker in
// Result.Segments: "me" for the person at this Mac, else "s1", "s2"… in
// order of arrival; the streams of one StreamRequest.Speakers go on with
// the same numbers.
func (e *Engine) Stereo() asr.Streamer { return stereo{e} }

type stereo struct{ *Engine }

func (s stereo) Open(ctx context.Context, req asr.StreamRequest) (asr.Stream, error) {
	return s.open(ctx, req, true)
}

func (e *Engine) open(ctx context.Context, req asr.StreamRequest, stereo bool) (asr.Stream, error) {
	if req.SampleRate != 0 && req.SampleRate != asr.SampleRate {
		return nil, &asr.Error{Kind: asr.KindConfig, Provider: provider, Detail: fmt.Sprintf("sample rate %d, want %d", req.SampleRate, asr.SampleRate)}
	}
	e.mu.Lock()
	p, err := e.running()
	if err != nil {
		e.mu.Unlock()
		return nil, err
	}
	if e.stop != nil {
		e.stop.Stop()
	}
	var spk *speakers
	if stereo {
		spk = e.meetingSpeakers(req.Speakers, p)
	}
	st, err := p.openStream(langCode(req.Lang), stereo, spk)
	e.mu.Unlock()
	if err != nil {
		return nil, err
	}
	if err := p.wait(ctx); err != nil {
		st.Close()
		return nil, err
	}
	go func() {
		select {
		case <-ctx.Done():
			st.end(asr.Event{Kind: asr.EventError, Err: &asr.Error{Kind: asr.KindCancelled, Provider: provider, Err: ctx.Err()}}, true)
		case <-st.done:
		}
	}()
	return st, nil
}

// langCode is the model's language for a BCP 47 tag ("zh-Hans": "zh").
func langCode(tag string) string {
	code, _, _ := strings.Cut(strings.TrimSpace(tag), "-")
	return strings.ToLower(code)
}

// proc is one voxtnew-ane process and its streams.
type proc struct {
	cmd     *exec.Cmd
	in      io.WriteCloser
	ready   chan struct{} // closed once the models are loaded or the process ended
	onEmpty func()        // its last stream ended

	wmu sync.Mutex // one frame at a time on in

	mu      sync.Mutex
	streams map[byte]*stream
	next    byte
	dead    error
}

// args are voxtnew-ane's: serve <Dir> [VAD [Diar]].
func (e *Engine) args() []string {
	switch {
	case e.VAD == "":
		return []string{"serve", e.Dir}
	case e.Diar == "":
		return []string{"serve", e.Dir, e.VAD}
	}
	return []string{"serve", e.Dir, e.VAD, e.Diar}
}

func startProc(bin string, args []string, logf func(string)) (*proc, error) {
	cmd := exec.Command(bin, args...)
	in, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	out, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}
	errOut, err := cmd.StderrPipe()
	if err != nil {
		return nil, err
	}
	if err := cmd.Start(); err != nil {
		return nil, &asr.Error{Kind: asr.KindConfig, Provider: provider, Detail: "start " + bin, Err: err}
	}
	go func() {
		sc := bufio.NewScanner(errOut)
		for sc.Scan() {
			if logf != nil {
				logf(sc.Text())
			}
		}
	}()
	p := &proc{cmd: cmd, in: in, ready: make(chan struct{}), streams: map[byte]*stream{}}
	lines := bufio.NewScanner(out)
	lines.Buffer(make([]byte, 64<<10), 4<<20)
	go p.read(lines)
	return p, nil
}

// wait blocks until the models are loaded and returns the load error, if any.
func (p *proc) wait(ctx context.Context) error {
	select {
	case <-p.ready:
		return p.deadErr()
	case <-ctx.Done():
		return ctx.Err()
	}
}

// close ends the input. The process exits, and read ends each open stream
// with an error.
func (p *proc) close() {
	p.wmu.Lock()
	defer p.wmu.Unlock()
	_ = p.in.Close() // the process may be gone already
}

func (p *proc) open() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	return len(p.streams)
}

func (p *proc) deadErr() error {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.dead
}

// openStream gives a stream the next free number (1 to 255) and opens it;
// spk is its meeting's numbering, nil for none.
func (p *proc) openStream(lang string, stereo bool, spk *speakers) (*stream, error) {
	p.mu.Lock()
	if p.dead != nil {
		defer p.mu.Unlock()
		return nil, p.dead
	}
	if len(p.streams) >= 255 {
		p.mu.Unlock()
		return nil, &asr.Error{Kind: asr.KindServer, Provider: provider, Detail: "255 streams open", Retryable: true}
	}
	for {
		p.next++
		if _, used := p.streams[p.next]; p.next != 0 && !used {
			break
		}
	}
	st := &stream{p: p, id: p.next, stereo: stereo, spk: spk, events: make(chan asr.Event, 64), done: make(chan struct{})}
	p.streams[st.id] = st
	p.mu.Unlock()
	payload := lang
	if spk != nil {
		payload += "\n" + spk.key
	}
	if err := p.write('O', st.id, []byte(payload)); err != nil {
		p.mu.Lock()
		delete(p.streams, st.id) // not forget: the caller holds Engine.mu, which onEmpty takes
		p.mu.Unlock()
		return nil, err
	}
	return st, nil
}

// forget removes st, true if it was open.
func (p *proc) forget(st *stream) bool {
	p.mu.Lock()
	open := p.streams[st.id] == st
	if open {
		delete(p.streams, st.id)
	}
	empty := len(p.streams) == 0 && p.dead == nil
	p.mu.Unlock()
	if open && empty && p.onEmpty != nil {
		p.onEmpty()
	}
	return open
}

func (p *proc) write(op, id byte, payload []byte) error {
	p.wmu.Lock()
	defer p.wmu.Unlock()
	h := [6]byte{op, id}
	binary.LittleEndian.PutUint32(h[2:], uint32(len(payload)))
	if _, err := p.in.Write(append(h[:], payload...)); err != nil {
		return &asr.Error{Kind: asr.KindServer, Provider: provider, Detail: BinName + " input", Retryable: true, Err: err}
	}
	return nil
}

type message struct {
	Ev     string  `json:"ev"`
	Stream int     `json:"stream"`
	Text   string  `json:"text"`
	Lang   string  `json:"lang"`
	Msg    string  `json:"msg"`
	End    float64 `json:"end"` // a piece's end in seconds of the stream
	Start  float64 `json:"start"`
	// Speaker is the speaker index of a stereo piece, in order of arrival.
	// Me is true when that speaker is the person at this Mac; without system
	// audio it comes alone.
	Speaker *int  `json:"speaker"`
	Me      *bool `json:"me"`
}

// speakers returns the speaker of a piece or a partial as Result.Segments,
// numbered by spk; nil when unknown.
func (m message) speakers(spk *speakers, piece bool) []asr.SpeakerSegment {
	label := "me"
	switch {
	case m.Me != nil && *m.Me:
	case m.Speaker != nil:
		label = spk.label(*m.Speaker, piece)
	default:
		return nil
	}
	return []asr.SpeakerSegment{{Start: seconds(m.Start), End: seconds(m.End), Speaker: label}}
}

// read routes each event to its stream. When the process exits, every open
// stream ends with the exit error.
func (p *proc) read(lines *bufio.Scanner) {
	isReady := false
	for lines.Scan() {
		var m message
		if json.Unmarshal(lines.Bytes(), &m) != nil {
			continue
		}
		if m.Ev == "ready" {
			if !isReady {
				isReady = true
				close(p.ready)
			}
			continue
		}
		p.mu.Lock()
		st := p.streams[byte(m.Stream)]
		p.mu.Unlock()
		if st == nil {
			continue // an abandoned stream's
		}
		switch m.Ev {
		case "partial":
			st.send(asr.Event{Kind: asr.EventPartial, Text: m.Text, Result: asr.Result{Segments: m.speakers(st.spk, false)}})
		case "piece":
			st.send(asr.Event{Kind: asr.EventPiece, Text: m.Text, Result: asr.Result{Text: m.Text, Duration: seconds(m.End), Segments: m.speakers(st.spk, true)}})
		case "final":
			st.end(asr.Event{Kind: asr.EventFinal, Text: m.Text, Result: asr.Result{Text: m.Text, Lang: m.Lang, Duration: st.sent()}}, false)
		case "error":
			st.end(asr.Event{Kind: asr.EventError, Err: &asr.Error{Kind: asr.KindServer, Provider: provider, Detail: m.Msg}}, false)
		}
	}
	err := p.cmd.Wait()
	dead := &asr.Error{Kind: asr.KindServer, Provider: provider, Detail: BinName + " exited", Retryable: true, Err: err}
	p.mu.Lock()
	p.dead = dead
	left := p.streams
	p.streams = map[byte]*stream{}
	p.mu.Unlock()
	if !isReady {
		close(p.ready)
	}
	for _, st := range left {
		st.end(asr.Event{Kind: asr.EventError, Err: dead}, false)
	}
}

func seconds(s float64) time.Duration { return time.Duration(s * float64(time.Second)) }
