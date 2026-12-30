package omni

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"sync"
	"time"

	"github.com/coder/websocket"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/speaker"
)

// SpeakerTuning is Sortformer's feed policy.
type SpeakerTuning struct {
	// FeedFrames is the audio of one feed, in the model's 80 ms frames.
	// The server diarizes each feed on its own (with the speaker cache and
	// FIFO of the earlier ones), so a feed is also how long a voice waits
	// for its frames: Voxt 1.x's 62 (4.96 s) was too late for a label as
	// it is spoken.
	FeedFrames int
}

// speakerFeedFrames is Windows's feed: 13 frames (1.04 s), within the 1.2 s
// of silence a meeting's pause sends (internal/meeting drain), so a pause
// gets the frames of all its speech. On the native CI's 14 diarization clips
// (RTX 5090, 12-29) its frames agree with 4.96 s feeds on 96.5% of the audio
// (lowest clip 91.0%), against 97.6% for 4.96 s feeds one sample short, the
// comparison's own noise; 0.56 s feeds fell to 94.6% (lowest 82.3%).
const speakerFeedFrames = 13

// sortformerFrameSamples is one 80 ms Sortformer frame at 16 kHz.
const sortformerFrameSamples = 1280

// feedSamples is a feed of FeedFrames frames: one sample less than the
// frames, as the server's front end yields one frame more for a whole
// multiple (1 + n/160 mel frames, ceil(mel/8) frames: 79,360 samples give
// 63, 79,359 give 62).
func (t SpeakerTuning) feedSamples() int { return t.FeedFrames*sortformerFrameSamples - 1 }

// speakerRequestTimeout finds a stuck server, as speakerrt's does the Core
// ML process: a feed answers in about 20 ms on an RTX GPU. A server's first
// feeds compile kernels instead (Warm).
const speakerRequestTimeout = 10 * time.Second

// speakerWarmFeeds is the warm-up: past the 188 frames of the FIFO and the
// 188 of the speaker cache, so that it reaches the cache's first
// compression. With no kernels compiled yet (a new runtime build), the first
// feed took 8 s and the one that first compresses 16 s (12-29, RTX 5090);
// they would stop a meeting's labels at its 30th second. Compiled, the
// warm-up takes about half a second.
const speakerWarmFeeds = 32

// sortformerSlots is the speakers the checkpoint tells apart.
const sortformerSlots = 4

// Speakers is Sortformer on the runtime (speaker.Model): each Open is a
// stream with its own speaker state on one shared server.
type Speakers struct {
	rt   *Runtime
	spec Spec
	dir  string
}

var _ speaker.Model = (*Speakers)(nil)

// NewSpeakers is Sortformer (SpeakerSortformer) installed in modelDir
// (config.json and model.safetensors), on rt. Nothing starts yet.
func NewSpeakers(rt *Runtime, modelDir string) (*Speakers, error) {
	spec, _ := Lookup(SpeakerSortformer)
	if err := checkDir(modelDir); err != nil {
		return nil, err
	}
	return &Speakers{rt: rt, spec: spec, dir: modelDir}, nil
}

// Open starts the server if it is not running and warms it (Warm), then
// opens the meeting's stream (/v1/diarization/stream).
func (m *Speakers) Open(ctx context.Context) (speaker.Stream, error) {
	l, err := m.rt.acquire(ctx, m.spec, m.dir, "")
	if err != nil {
		return nil, err
	}
	var conn *websocket.Conn
	if err = m.warm(ctx, l); err == nil {
		conn, err = m.dial(ctx, l)
	}
	if err != nil {
		l.release()
		return nil, err
	}
	return &speakerStream{leasedConn: leasedConn{l: l, conn: conn}, feed: m.spec.Speaker.feedSamples()}, nil
}

// Warm starts the server and compiles its kernels, on a stream of its own
// that no meeting reads, then lets the server idle out.
func (m *Speakers) Warm(ctx context.Context) error {
	l, err := m.rt.acquire(ctx, m.spec, m.dir, "")
	if err != nil {
		return err
	}
	defer l.release()
	return m.warm(ctx, l)
}

// warm feeds a server that has not compiled its kernels yet speakerWarmFeeds
// feeds of quiet noise, within the start's timeout: compiling is part of
// starting.
func (m *Speakers) warm(ctx context.Context, l *lease) error {
	if l.p.warmed.Load() {
		return nil
	}
	conn, err := m.dial(ctx, l)
	if err != nil {
		return err
	}
	defer conn.CloseNow()
	ctx, cancel := context.WithTimeout(ctx, m.rt.cfg.StartTimeout)
	defer cancel()
	noise := rand.New(rand.NewPCG(1, 2))
	msg := make([]byte, 4*m.spec.Speaker.feedSamples())
	for range speakerWarmFeeds {
		for i := 0; i < len(msg); i += 4 {
			binary.LittleEndian.PutUint32(msg[i:], math.Float32bits(float32(noise.NormFloat64()*0.05)))
		}
		if _, err := exchangeFeed(ctx, conn, msg); err != nil {
			return err
		}
	}
	l.p.warmed.Store(true)
	return nil
}

func (m *Speakers) dial(ctx context.Context, l *lease) (*websocket.Conn, error) {
	dctx, cancel := context.WithTimeout(ctx, asr.ConnectTimeout)
	defer cancel()
	conn, err := l.dial(dctx, "/v1/diarization/stream")
	if err != nil {
		return nil, err
	}
	conn.SetReadLimit(4 << 20)
	return conn, nil
}

// speakerStream is one meeting's speaker state on the server.
type speakerStream struct {
	leasedConn
	feed int
	mu   sync.Mutex
	rest []byte // PCM16 short of a feed, a half sample included
	sent int64  // samples fed so far: the frames' clock
}

// Push sends each whole feed and returns its frames. The server's frames
// are 80 ms of the model's clock; they are laid over the feed's audio, so
// that the frames' time is the audio's however the server rounds.
func (s *speakerStream) Push(ctx context.Context, pcm []byte) ([]speaker.Frame, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.rest = append(s.rest, pcm...)
	var frames []speaker.Frame
	msg := make([]byte, 4*s.feed)
	for len(s.rest) >= s.feed*2 {
		pcmFloats(msg, s.rest[:s.feed*2])
		s.rest = s.rest[s.feed*2:]
		rctx, cancel := context.WithTimeout(ctx, speakerRequestTimeout)
		scores, err := exchangeFeed(rctx, s.conn, msg)
		cancel()
		if err != nil {
			return frames, err
		}
		frames = append(frames, layFrames(s.sent, int64(s.feed), scores)...)
		s.sent += int64(s.feed)
	}
	return frames, nil
}

// layFrames spreads a feed's frames evenly over its samples, from the
// stream's sample start.
func layFrames(start, samples int64, scores [][sortformerSlots]float32) []speaker.Frame {
	at := func(i int) time.Duration {
		n := start + samples*int64(i)/int64(len(scores))
		return time.Duration(n) * time.Second / sampleRate
	}
	frames := make([]speaker.Frame, len(scores))
	for i, row := range scores {
		frames[i] = speaker.Frame{Start: at(i), End: at(i + 1)}
		copy(frames[i].Scores[:], row[:])
	}
	return frames
}

// exchangeFeed sends one feed (float32 LE) and reads its speaker
// probabilities, one row per frame.
func exchangeFeed(ctx context.Context, conn *websocket.Conn, msg []byte) ([][sortformerSlots]float32, error) {
	if err := conn.Write(ctx, websocket.MessageBinary, msg); err != nil {
		return nil, asr.NetError(ctx, Provider, err)
	}
	_, raw, err := conn.Read(ctx)
	if err != nil {
		return nil, asr.NetError(ctx, Provider, err)
	}
	var reply struct {
		Probabilities [][]float32 `json:"probabilities"`
		Error         string      `json:"error"`
	}
	if json.Unmarshal(raw, &reply) != nil || reply.Error != "" || len(reply.Probabilities) == 0 {
		return nil, fmt.Errorf("omni: speaker stream: %q", asr.Clip(string(raw), 120))
	}
	rows := make([][sortformerSlots]float32, len(reply.Probabilities))
	for i, row := range reply.Probabilities {
		if len(row) != sortformerSlots {
			return nil, fmt.Errorf("omni: speaker stream: a frame of %d speakers", len(row))
		}
		copy(rows[i][:], row)
	}
	return rows, nil
}

// Close ends the stream and releases the server.
func (s *speakerStream) Close() error {
	s.close()
	return nil // dropping the socket is the stream's end
}
