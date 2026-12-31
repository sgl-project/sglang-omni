package meeting

import (
	"context"
	"fmt"
	"sync"
	"sync/atomic"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
)

type track struct {
	src      Source
	job      string
	audio    session.Audio
	stopping bool
	done     chan struct{}            // closed once Record returned, its PCM is handled and its transcriber finished
	settled  chan struct{}            // closed after the track's reconnect decision has settled
	silero   bool                     // its live recognition has Silero, which decides Quiet (noteSpeech)
	mixed    bool                     // its audio goes to the meeting's merged stream (mixer), under Manager.mu
	floor    roomFloor                // Quiet without Silero (quiet.go), under Manager.mu
	voice    atomic.Pointer[voiceRun] // the system capture can outlive a change of mode
}

func (m *Manager) runTrack(ctx context.Context, src Source, audio session.Audio) *StartError {
	if audio == nil {
		return &StartError{
			Source:   src,
			Err:      fmt.Errorf("meeting: no capture for %s", src),
			Guidance: GuidanceSystem,
		}
	}
	job := m.nextJob(src)
	m.mu.Lock()
	if m.timeline == nil { // the meeting ended while a reconnect waited for the lock
		m.mu.Unlock()
		return &StartError{Source: src, Err: fmt.Errorf("meeting: ended before %s reopened", src)}
	}
	m.timeline.Begin(src, job, m.timeline.Elapsed())
	done := make(chan struct{})
	tr := &track{src: src, job: job, audio: audio, done: done, settled: make(chan struct{})}
	m.tracks[src] = tr
	var params proto.CaptureParams
	if src == SourceMic {
		params.Devices = m.micDevices
	}
	m.mu.Unlock()

	tx, err := m.newTrackTranscriber(ctx, src, job, tr)
	if err != nil { // the speech model, not the capture
		m.mu.Lock()
		if m.tracks[src] == tr { // not one a resume started meanwhile
			delete(m.tracks, src)
		}
		m.mu.Unlock()
		return &StartError{Source: src, Err: err, Guidance: GuidanceModel}
	}
	if tx != nil {
		m.mu.Lock()
		if src == SourceSystem {
			tr.voice.Store(m.speakerRunLocked())
		}
		tr.silero = tx.silero
		m.mu.Unlock()
	}

	started := make(chan error, 1)
	// The capture callback runs on the helper's reader and must not
	// block (helper.Call). Apple Speech's Send is itself a helper call,
	// so the PCM goes through a queue to a goroutine of its own.
	pcm := newPCMQueue()
	pumped := make(chan struct{})
	go func() {
		defer close(pumped)
		for {
			chunk, ok := pcm.pop()
			if !ok {
				return
			}
			m.mu.Lock()
			var mix *mixer
			var end int64
			if m.tracks[src] == tr && m.archive != nil {
				_ = m.archive.WriteAt(src, chunk.data, chunk.hostMS)
				end = m.archive.End(src)
				if src == SourceMic {
					m.inputs.micFrame(end, chunk.received)
				}
				if mix = m.mix; mix == nil && tx != nil {
					tx.noteArchive(len(chunk.data), end)
				}
				m.diag.track(src).pcm = m.cfg.Now()
			}
			m.mu.Unlock()
			switch {
			case mix != nil:
				mix.add(src, chunk.data, end)
			case tx != nil && tx.mix == nil:
				if err := tx.onPCM(ctx, chunk.data); err != nil {
					m.noteTrackError(src, err)
				}
			}
		}
	}()
	go func() {
		var voiceMu sync.Mutex
		var voiceBytes int64
		_, err := audio.Record(ctx, job, params, func(ev session.AudioEvent) {
			if ev.Started != nil {
				select {
				case started <- nil:
				default:
				}
			}
			if ev.PCM != nil {
				if !m.timeline.acceptJob(src, ev.PCM.Job) {
					return
				}
				// Speaker input bypasses the ASR pump. Even a blocked Send
				// cannot stop independent acoustic identity updates.
				if src == SourceSystem && tx != nil {
					voiceMu.Lock()
					if voice := tr.voice.Load(); voice != nil {
						voice.offer(tx.timeBase+time.Duration(voiceBytes)*time.Second/asr.BytesPerSecond, ev.PCM.Data)
					}
					voiceBytes += int64(len(ev.PCM.Data))
					voiceMu.Unlock()
				}
				pcm.push(pcmChunk{data: ev.PCM.Data, hostMS: ev.PCM.HostMS, received: m.cfg.Now()})
			}
			if ev.Level != nil {
				if !m.timeline.acceptJob(src, ev.Level.Job) {
					return
				}
				m.mu.Lock()
				levels := map[Source][]float64{}
				for k, v := range m.snap.Levels {
					levels[k] = v
				}
				// A new map and slice: snapshots handed out keep theirs.
				h := append(append([]float64(nil), levels[src]...), session.Level(ev.Level.RMS))
				levels[src] = h[max(len(h)-session.Bars, 0):]
				m.snap.Levels = levels
				m.snap.Elapsed = m.timeline.Elapsed()
				if tr := m.tracks[src]; tr != nil && !tr.silero && tr.floor.heard(m.snap.Elapsed, ev.Level.RMS) {
					m.heard = m.snap.Elapsed // no Silero on this track: its level over the room's floor
				}
				m.snap.Quiet = max(m.snap.Elapsed-m.heard, 0)
				m.mu.Unlock()
				m.noteLevel(src, ev.Level.RMS)
			}
		})
		if err != nil {
			// A slow Final must not hide the capture error behind the startup timeout.
			select {
			case started <- err:
			default:
			}
		}
		pcm.close()
		<-pumped
		// Decided before the Final: a lost track must reconnect even when
		// the streaming ASR connection hangs (wake from sleep, network loss).
		m.mu.Lock()
		lost := m.tracks[src] == tr && !tr.stopping
		m.mu.Unlock()
		if lost {
			m.loseMixed(tr) // mix.go
		}
		if tx != nil {
			finished := make(chan struct{})
			go func() {
				// The capture's original error takes precedence over a Final teardown error.
				_ = tx.finish(context.Background())
				close(finished)
			}()
			if lost {
				select {
				case <-finished:
				case <-time.After(lostFinalWait): // the late Final is dropped once the new track is installed
				}
			} else {
				<-finished
			}
		}
		close(done)
		m.mu.Lock()
		reconnect := lost && m.tracks[src] == tr && !tr.stopping
		m.mu.Unlock()
		if reconnect {
			m.handleTrackLost(ctx, src)
		}
		close(tr.settled)
	}()
	select {
	case err := <-started:
		if err != nil {
			guidance := GuidanceMic
			if src == SourceSystem {
				guidance = GuidanceSystem
			}
			return &StartError{Source: src, Err: err, Guidance: guidance}
		}
		return nil
	case <-time.After(5 * time.Second):
		return &StartError{Source: src, Err: fmt.Errorf("meeting: capture start timeout")}
	case <-ctx.Done():
		return &StartError{Source: src, Err: ctx.Err()}
	}
}

// lostFinalWait bounds how long a lost track waits for its transcriber's
// Final before it reconnects.
var lostFinalWait = 5 * time.Second

// stop ends the capture first, so the transcriber sees its last PCM
// before it finishes.
func (t *track) stop() {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	// Teardown continues to the shared deadline even when the helper refuses Stop.
	_ = t.audio.Stop(ctx, t.job)
	select {
	case <-t.done:
	case <-ctx.Done(): // a helper that never answers Stop; its PCM pump may still be running
		// shortcut: with the final pass off, a tail Final slower than this is lost (CHANGELOG #4409); wait for it there if users hit it.
	}
}

// pcmQueue hands capture PCM from the helper's reader to the track's
// goroutine; it never blocks push, as a dropped chunk is lost audio.
type pcmQueue struct {
	mu     sync.Mutex
	chunks []pcmChunk
	closed bool
	ready  chan struct{}
}

func newPCMQueue() *pcmQueue { return &pcmQueue{ready: make(chan struct{}, 1)} }

// pcmChunk is a capture.pcm frame's audio and capture time.
type pcmChunk struct {
	received time.Time
	data     []byte
	hostMS   float64
}

func (q *pcmQueue) push(b pcmChunk) {
	q.mu.Lock()
	q.chunks = append(q.chunks, b)
	q.mu.Unlock()
	q.wake()
}

func (q *pcmQueue) close() {
	q.mu.Lock()
	q.closed = true
	q.mu.Unlock()
	q.wake()
}

func (q *pcmQueue) wake() {
	select {
	case q.ready <- struct{}{}:
	default:
	}
}

// pop waits for the next chunk; false once closed and drained.
func (q *pcmQueue) pop() (pcmChunk, bool) {
	for {
		q.mu.Lock()
		if len(q.chunks) > 0 {
			b := q.chunks[0]
			q.chunks = q.chunks[1:]
			q.mu.Unlock()
			return b, true
		}
		closed := q.closed
		q.mu.Unlock()
		if closed {
			return pcmChunk{}, false
		}
		<-q.ready
	}
}

// noteSpeech is a track's Silero hearing someone now (Snapshot.Quiet).
func (m *Manager) noteSpeech(src Source) {
	m.mu.Lock()
	m.diag.track(src).speech = m.cfg.Now()
	if m.timeline != nil {
		m.heard = m.timeline.Elapsed()
	}
	m.mu.Unlock()
}
