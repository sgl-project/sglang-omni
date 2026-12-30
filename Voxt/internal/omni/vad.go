package omni

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"mime/multipart"
	"net/http"
	"strconv"
	"sync"
	"time"

	"github.com/coder/websocket"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

// VAD is Silero VAD on the runtime (vad.Model): one server shared by
// every detector, started on first use, stopped when idle.
type VAD struct {
	rt   *Runtime
	spec Spec
	dir  string
}

var _ vad.Model = (*VAD)(nil)

// NewVAD is Silero VAD (VADSilero) installed in modelDir (config.json and
// model.safetensors), on rt. Nothing starts yet.
func NewVAD(rt *Runtime, modelDir string) (*VAD, error) {
	spec, _ := Lookup(VADSilero)
	if err := checkDir(modelDir); err != nil {
		return nil, err
	}
	return &VAD{rt: rt, spec: spec, dir: modelDir}, nil
}

// Warm starts the server in the background.
func (v *VAD) Warm() { v.rt.Warm(v.spec, v.dir, "") }

// Hold keeps Silero loaded until release (meeting capture).
func (v *VAD) Hold(ctx context.Context) (func(), error) {
	return v.rt.Hold(ctx, HoldTarget{Spec: v.spec, Dir: v.dir})
}

// Speech finds the speech in a recording (/v1/vad/speech_timestamps, with
// the tuned threshold, minimum speech and silence, and padding).
func (v *VAD) Speech(ctx context.Context, pcm []byte, rate int) ([]vad.Segment, error) {
	return v.speechTimed(ctx, 0, pcm, rate, *v.spec.VAD)
}

// speechTimed is Speech with t as the tuning of the request.
func (v *VAD) speechTimed(ctx context.Context, requestID uint64, pcm []byte, rate int, t VADTuning) ([]vad.Segment, error) {
	if rate != 0 && rate != sampleRate {
		return nil, fmt.Errorf("omni: the voice activity model takes 16 kHz, not %d Hz", rate)
	}
	started := time.Now()
	l, err := v.rt.acquire(ctx, v.spec, v.dir, "")
	logRequestStage(v.rt, requestID, "vad", "acquire", started, len(pcm), 0)
	if err != nil {
		return nil, err
	}
	defer l.release()
	started = time.Now()
	var b bytes.Buffer
	w := multipart.NewWriter(&b)
	_ = w.WriteField("threshold", strconv.FormatFloat(t.Threshold, 'g', -1, 64))
	_ = w.WriteField("min_speech_duration_ms", itoa(int(t.MinSpeech/time.Millisecond)))
	_ = w.WriteField("min_silence_duration_ms", itoa(int(t.MinSilence/time.Millisecond)))
	_ = w.WriteField("speech_pad_ms", itoa(int(t.SpeechPad/time.Millisecond)))
	fw, _ := w.CreateFormFile("file", "audio.wav")
	_, _ = fw.Write(asr.WAV(pcm, sampleRate))
	_ = w.Close()
	logRequestStage(v.rt, requestID, "vad", "multipart", started, len(pcm), b.Len())
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, l.endpoint().base()+"/v1/vad/speech_timestamps", &b)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", w.FormDataContentType())
	started = time.Now()
	resp, err := loopback.Do(req)
	logRequestStage(v.rt, requestID, "vad", "http_headers", started, b.Len(), 0)
	if err != nil {
		return nil, asr.NetError(ctx, Provider, err)
	}
	defer resp.Body.Close()
	started = time.Now()
	var raw []byte
	var segs []vad.Segment
	defer func() { logRequestStage(v.rt, requestID, "vad", "read_parse", started, len(raw), len(segs)) }()
	raw, err = io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if err != nil {
		return nil, asr.NetError(ctx, Provider, err)
	}
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("omni: voice activity detection answered %d", resp.StatusCode)
	}
	var out struct {
		Timestamps *[]struct {
			Start *int `json:"start"`
			End   *int `json:"end"`
		} `json:"timestamps"`
	}
	if json.Unmarshal(raw, &out) != nil || out.Timestamps == nil {
		return nil, fmt.Errorf("omni: an unreadable voice activity answer")
	}
	segs = make([]vad.Segment, 0, len(*out.Timestamps))
	for _, ts := range *out.Timestamps {
		if ts.Start == nil || ts.End == nil || *ts.Start > *ts.End {
			return nil, fmt.Errorf("omni: an unreadable voice activity range")
		}
		segs = append(segs, vad.Segment{Start: *ts.Start, End: *ts.End})
	}
	return segs, nil
}

// Open starts a stream detector (/v1/vad/stream): the server keeps this
// stream's state; each 512-sample chunk is one exchange.
func (v *VAD) Open(ctx context.Context) (vad.ModelStream, error) {
	// The start and the dial are bounded; ctx then bounds the stream.
	dctx, cancel := context.WithTimeout(ctx, asr.ConnectTimeout)
	defer cancel()
	l, err := v.rt.acquire(dctx, v.spec, v.dir, "")
	if err != nil {
		return nil, err
	}
	conn, err := l.dial(dctx, "/v1/vad/stream")
	if err != nil {
		l.release()
		return nil, err
	}
	return &vadStream{ctx: ctx, leasedConn: leasedConn{l: l, conn: conn}, t: v.spec.VAD}, nil
}

// leasedConn is a stream's socket on the server it holds.
type leasedConn struct {
	l    *lease
	conn *websocket.Conn
	once sync.Once
}

// dial opens the server's websocket at path.
func (l *lease) dial(ctx context.Context, path string) (*websocket.Conn, error) {
	ep := l.endpoint()
	conn, _, err := websocket.Dial(ctx, fmt.Sprintf("ws://%s:%d%s", ep.host, ep.port, path), &websocket.DialOptions{HTTPClient: loopback})
	if err != nil {
		return nil, asr.NetError(ctx, Provider, err)
	}
	return conn, nil
}

// close drops the socket, the stream's end, and releases the server.
func (c *leasedConn) close() {
	c.once.Do(func() {
		c.conn.CloseNow()
		c.l.release()
	})
}

// pcmFloats writes PCM16 samples as the float32 LE samples the servers read.
func pcmFloats(msg, pcm []byte) {
	for i := range len(pcm) / 2 {
		v := float32(int16(binary.LittleEndian.Uint16(pcm[i*2:]))) / 32768
		binary.LittleEndian.PutUint32(msg[i*4:], math.Float32bits(v))
	}
}

// vadStream is one stream's detector.
type vadStream struct {
	ctx context.Context
	leasedConn
	t    *VADTuning
	rest []byte // PCM short of a chunk
}

func (s *vadStream) Chunk() int         { return s.t.Chunk }
func (s *vadStream) Threshold() float64 { return s.t.Threshold }

// Feed sends each whole chunk as float32 samples and reads its
// probability (the server answers once per message, with the last
// chunk's).
func (s *vadStream) Feed(pcm []byte) ([]float64, error) {
	s.rest = append(s.rest, pcm...)
	size := s.t.Chunk * 2
	var probs []float64
	msg := make([]byte, s.t.Chunk*4)
	for len(s.rest) >= size {
		pcmFloats(msg, s.rest[:size])
		s.rest = s.rest[size:]
		p, err := s.exchange(msg)
		if err != nil {
			return probs, err
		}
		probs = append(probs, p)
	}
	return probs, nil
}

func (s *vadStream) exchange(msg []byte) (float64, error) {
	ctx, cancel := context.WithTimeout(s.ctx, vad.ModelTimeout)
	defer cancel()
	if err := s.conn.Write(ctx, websocket.MessageBinary, msg); err != nil {
		return 0, asr.NetError(ctx, Provider, err)
	}
	_, raw, err := s.conn.Read(ctx)
	if err != nil {
		return 0, asr.NetError(ctx, Provider, err)
	}
	var reply struct {
		Probability *float64 `json:"probability"`
		Error       string   `json:"error"`
	}
	if json.Unmarshal(raw, &reply) != nil || reply.Error != "" || reply.Probability == nil {
		return 0, fmt.Errorf("omni: voice activity stream: %q", asr.Clip(string(raw), 120))
	}
	return *reply.Probability, nil
}

// Close ends the stream and releases the server.
func (s *vadStream) Close() { s.close() }
