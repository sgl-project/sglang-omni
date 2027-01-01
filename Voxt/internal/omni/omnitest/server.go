package omnitest

import (
	"bufio"
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/coder/websocket"
)

// speechRMS is the level over which the fake hears speech (-34 dBFS).
const speechRMS = 0.02

// Main runs the fake server and exits.
func Main() {
	o := opts()
	args := os.Args[1:]
	// The flag checks come first and record nothing, as the real server's
	// argument parsing fails before it serves (Runtime's probe).
	if limit := arg(args, "--cache-limit-mb"); limit != "" {
		if mb, err := strconv.Atoi(limit); o.Older || err != nil || mb < -1 {
			if o.Older {
				fmt.Fprintln(os.Stderr, "unknown argument --cache-limit-mb")
			} else {
				fmt.Fprintln(os.Stderr, "--cache-limit-mb must be 0 to 1073741824, or -1 for MLX's limit")
			}
			os.Exit(2)
		}
	}
	if keep := arg(args, "--keep-weights-resident"); keep != "" && (o.Older || keep != "on" && keep != "off") {
		if o.Older {
			fmt.Fprintln(os.Stderr, "unknown argument --keep-weights-resident")
		} else {
			fmt.Fprintln(os.Stderr, "--keep-weights-resident must be on or off")
		}
		os.Exit(2)
	}
	if o.NoDraft && arg(args, "--draft-model-path") != "" {
		fmt.Fprintln(os.Stderr, "unknown argument --draft-model-path")
		os.Exit(2)
	}
	binName := strings.TrimSuffix(filepath.Base(os.Args[0]), ".exe")
	record(o, Record{Event: "launch", Args: args, Binary: binName})
	emit := func(v map[string]any) {
		b, _ := json.Marshal(v)
		fmt.Fprintf(os.Stdout, "%s\n", b)
	}
	if slices.Contains(o.NoGPUBinaries, binName) {
		emit(map[string]any{"event": "failed", "reason": "model load failed: no usable NVIDIA GPU: none found"})
		os.Exit(1)
	}
	switch o.Mode {
	case ModeFail:
		emit(map[string]any{"event": "failed", "reason": "model load failed: fake"})
		os.Exit(1)
	case ModeNoGPU:
		emit(map[string]any{"event": "failed", "reason": "model load failed: no usable NVIDIA GPU: none found"})
		os.Exit(1)
	case ModeHang:
		for {
			time.Sleep(time.Hour) // (a bare select{} is a deadlock to the runtime)
		}
	}
	if arg(args, "--model-directory") == "" {
		fmt.Fprintln(os.Stderr, "--model-path is required")
		os.Exit(2)
	}
	time.Sleep(o.Load)
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		emit(map[string]any{"event": "failed", "reason": err.Error()})
		os.Exit(1)
	}
	if o.LiveStall {
		ln = &smallRecvListener{ln}
	}
	kind := arg(args, "--model-kind")
	// A shutdown ends the open live sessions and streams and waits for their records
	// before it exits; mu keeps a new session from starting meanwhile.
	var mu sync.Mutex
	var sessions sync.WaitGroup
	ending, endSessions := context.WithCancel(context.Background())
	mux := http.NewServeMux()
	mux.HandleFunc("/health", func(w http.ResponseWriter, _ *http.Request) {
		_ = json.NewEncoder(w).Encode(map[string]any{"status": "healthy", "running": true})
	})
	// session counts a live session or stream, whose record a shutdown waits for.
	session := func(serve func(Opts, http.ResponseWriter, *http.Request)) http.HandlerFunc {
		return func(w http.ResponseWriter, r *http.Request) {
			mu.Lock()
			sessions.Add(1)
			mu.Unlock()
			defer sessions.Done()
			serve(o, w, r.WithContext(ending))
		}
	}
	if kind == "sortformer" {
		mux.HandleFunc("/v1/diarization/stream", session(diarizationStream))
	} else if kind == "silero_vad" {
		mux.HandleFunc("/v1/vad/speech_timestamps", func(w http.ResponseWriter, r *http.Request) { timestamps(o, w, r) })
		mux.HandleFunc("/v1/vad/stream", func(w http.ResponseWriter, r *http.Request) { vadStream(o, w, r) })
	} else {
		mux.HandleFunc("/v1/audio/transcriptions", func(w http.ResponseWriter, r *http.Request) { final(o, w, r) })
		mux.HandleFunc("/v1/realtime", session(realtime))
	}
	go func() { _ = http.Serve(ln, mux) }()
	emit(map[string]any{"event": "ready", "host": "127.0.0.1", "port": ln.Addr().(*net.TCPAddr).Port,
		"model_name": "fake-" + kind, "server_pid": os.Getpid(), "startup_s": 0.01})
	if o.Mode == ModeDeaf {
		for {
			time.Sleep(time.Hour)
		}
	}
	sc := bufio.NewScanner(os.Stdin)
	for sc.Scan() {
		if strings.Contains(sc.Text(), `"shutdown"`) {
			mu.Lock()
			endSessions()
			sessions.Wait()
			record(o, Record{Event: "shutdown"})
			emit(map[string]any{"event": "stopped"})
			os.Exit(0)
		}
	}
	os.Exit(0) // stdin closed: the owner is gone
}

// finals counts the Finals this server answered.
var finals atomic.Int32

// final answers a transcription: heartbeats while it "decodes", then the
// done event with the generation metadata.
func final(o Opts, w http.ResponseWriter, r *http.Request) {
	n := int(finals.Add(1))
	if err := r.ParseMultipartForm(64 << 20); err != nil {
		http.Error(w, `{"detail":"bad form"}`, http.StatusBadRequest)
		return
	}
	fields := map[string]string{}
	for k, v := range r.MultipartForm.Value {
		fields[k] = v[0]
	}
	samples := 0
	var audio string
	if f, _, err := r.FormFile("file"); err == nil {
		b, _ := io.ReadAll(f)
		samples = max(len(b)-44, 0) / 2
		if o.RecordAudio {
			audio = base64.StdEncoding.EncodeToString(b[min(44, len(b)):])
		}
	}
	record(o, Record{Event: "final", Host: r.Host, Fields: fields, Samples: samples, Audio: audio})
	if err := waitAtTestGate(r.Context(), o, "final", samples); err != nil || r.Context().Err() != nil {
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	w.WriteHeader(http.StatusOK)
	fl, _ := w.(http.Flusher)
	flush := func() {
		if fl != nil {
			fl.Flush()
		}
	}
	flush()
	switch o.Mode {
	case ModeStall:
		<-r.Context().Done()
		return
	case ModeCrashFinal:
		if o.ExitDelay > 0 {
			// Error the Final to the client so its lease releases (idle)
			// before the process exits (unloaded): the in-use crash's
			// otherwise racy idle-first order then happens every run.
			_, _ = io.WriteString(w, `data: {"type":"error","error":{"type":"server_error","code":"transcription_failed","message":"Transcription failed."}}`+"\n\n")
			_, _ = io.WriteString(w, "data: [DONE]\n\n")
			flush()
			time.Sleep(o.ExitDelay)
		}
		os.Exit(3)
	}
	for end := time.Now().Add(o.Delay); time.Now().Before(end); time.Sleep(20 * time.Millisecond) {
		if r.Context().Err() != nil {
			record(o, Record{Event: "final-cancelled", Samples: samples})
			return
		}
		_, _ = io.WriteString(w, ":\n\n")
		flush()
	}
	if o.Mode == ModeError || o.FailFrom > 0 && n >= o.FailFrom || o.FailAt == n {
		_, _ = io.WriteString(w, `data: {"type":"error","error":{"type":"server_error","code":"transcription_failed","message":"Transcription failed."}}`+"\n\n")
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
		return
	}
	language := fields["language"]
	if language == "" {
		language = "Chinese"
	}
	text := strings.ReplaceAll(o.Text, "{n}", strconv.Itoa(n))
	if fields["prompt"] == "" && o.NoPromptText != "" {
		text = o.NoPromptText
	}
	if o.Echo && fields["prompt"] != "" {
		text += strings.Join(strings.Split(fields["prompt"], "\n"), "，") + "。"
	}
	finish := "stop"
	if o.TokenLimit {
		finish = "length"
	}
	metadata := map[string]any{"generated_token_count": 10, "language": language, "finish_reason": finish}
	if o.WindowTexts != nil {
		metadata["window_texts"] = o.WindowTexts
	}
	body := map[string]any{"type": "transcript.text.done", "text": text, "generation_metadata": metadata}
	if o.Segments {
		first, second := "first", "second"
		if o.SegmentTags {
			first, second = "[0.25][S01]first[1.00]", "[1.25][S02]second[2.00]"
		}
		body["segments"] = []map[string]any{
			{"start": 0.5, "end": 1.5, "speaker": "S01", "text": first},
			{"start": 1.5, "end": 2.5, "speaker": "S02", "text": second},
		}
	}
	done, _ := json.Marshal(body)
	fmt.Fprintf(w, "data: %s\n\ndata: [DONE]\n\n", done)
	flush()
}

// smallRecvListener gives accepted sockets a small receive buffer, so a
// client whose server stopped reading (Opts.LiveStall) blocks on its
// socket writes quickly and for certain. A buffer the kernel refuses
// fails the accept: the stall tests prove nothing without it.
type smallRecvListener struct{ net.Listener }

func (l *smallRecvListener) Accept() (net.Conn, error) {
	c, err := l.Listener.Accept()
	if tc, ok := c.(*net.TCPConn); err == nil && ok {
		if err := tc.SetReadBuffer(16 << 10); err != nil {
			_ = c.Close()
			return nil, fmt.Errorf("smallRecvListener: %w", err)
		}
	}
	return c, err
}

// realtime is a manual-turn session: a partial after the first 100 ms of
// audio and then each second, the final segment on commit.
func realtime(o Opts, w http.ResponseWriter, r *http.Request) {
	c, err := websocket.Accept(w, r, nil)
	if err != nil {
		return
	}
	defer c.CloseNow()
	// As the real server: an append of the audio recorded while the model
	// loaded can be far over the library's 32 KB default.
	c.SetReadLimit(-1)
	ctx := r.Context()
	idx := 0
	send := func(v map[string]any) {
		idx++
		v["event_index"] = idx
		b, _ := json.Marshal(v)
		_ = c.Write(ctx, websocket.MessageText, b)
	}
	samples, next, language := 0, 1600, ""
	fields := map[string]string{}
	segs := 0
	stalled := false
	defer func() {
		fields["language"] = language
		record(o, Record{Event: "live", Host: r.Host, Samples: samples, Fields: fields})
		// The runtime forwards stderr to its log: a test can wait for
		// the session's end instead of polling the record file.
		fmt.Fprintf(os.Stderr, "live session ended: %d samples\n", samples)
	}()
	for {
		if stalled {
			<-ctx.Done() // a hung server: it never reads again
			return
		}
		_, b, err := c.Read(ctx)
		if err != nil {
			return
		}
		var ev struct {
			Type        string         `json:"type"`
			Audio       string         `json:"audio"`
			StartSample int            `json:"start_sample"`
			Session     map[string]any `json:"session"`
		}
		_ = json.Unmarshal(b, &ev)
		switch ev.Type {
		case "session.update":
			language, _ = ev.Session["language"].(string)
			for _, k := range []string{"prompt", "final_prompt"} {
				if v, ok := ev.Session[k].(string); ok {
					fields[k] = v
				}
			}
			send(map[string]any{"type": "transcription_session.updated", "session_id": "fake-session"})
			stalled = o.LiveStall
		case "input_audio_buffer.append":
			pcm, err := base64.StdEncoding.DecodeString(ev.Audio)
			if err != nil {
				send(map[string]any{"type": "error", "error": map[string]any{"code": "invalid_audio"}})
				continue
			}
			samples += len(pcm) / 2
			if samples >= next {
				next = samples + 16000
				if segs > 0 && o.LiveSegDelay > 0 {
					select {
					case <-time.After(o.LiveSegDelay):
					case <-ctx.Done():
						return
					}
				}
				segs++
				text := fmt.Sprintf("partial %d", samples/1600)
				if o.LiveMarkup {
					text = "[S01] " + text + "[2.62]"
				}
				send(map[string]any{"type": "transcription.segment", "segment_id": 0, "text": text, "is_final": false})
			}
		case "input_audio_buffer.final_start":
			start := strconv.Itoa(ev.StartSample)
			if fields["final_start"] != "" {
				start = fields["final_start"] + "," + start
			}
			fields["final_start"] = start
		case "input_audio_buffer.commit":
			send(map[string]any{"type": "transcription.segment", "segment_id": 0, "text": "live final", "is_final": true})
		case "transcription.done":
			if !o.LiveDrop {
				text := "live final"
				if o.LiveMarkup {
					text = o.Text
				}
				send(map[string]any{"type": "transcription.completed", "text": text})
			}
			return
		}
	}
}

// pcmRMS is the level of PCM16 (0–1).
func pcmRMS(pcm []byte) float64 {
	n := len(pcm) / 2
	if n == 0 {
		return 0
	}
	var sum float64
	for i := range n {
		v := float64(int16(binary.LittleEndian.Uint16(pcm[i*2:]))) / 32768
		sum += v * v
	}
	return math.Sqrt(sum / float64(n))
}

// timestamps finds the 512-sample chunks over speechRMS, joined into
// ranges; one shorter than the request's min_speech_duration_ms is left
// out, as the server leaves it out.
func timestamps(o Opts, w http.ResponseWriter, r *http.Request) {
	if o.Mode == ModeVADError {
		http.Error(w, `{"detail":"Voice activity detection failed."}`, http.StatusInternalServerError)
		return
	}
	if err := r.ParseMultipartForm(64 << 20); err != nil {
		http.Error(w, `{"detail":"bad form"}`, http.StatusBadRequest)
		return
	}
	f, _, err := r.FormFile("file")
	if err != nil {
		http.Error(w, `{"detail":"file is required"}`, http.StatusBadRequest)
		return
	}
	b, _ := io.ReadAll(f)
	pcm := b[min(44, len(b)):]
	fields := map[string]string{}
	for k, v := range r.MultipartForm.Value {
		fields[k] = v[0]
	}
	record(o, Record{Event: "vad-timestamps", Host: r.Host, Fields: fields, Samples: len(pcm) / 2})
	if err := waitAtTestGate(r.Context(), o, "vad", len(pcm)/2); err != nil || r.Context().Err() != nil {
		return
	}
	type ts struct {
		Start int `json:"start"`
		End   int `json:"end"`
	}
	out := []ts{}
	for i := 0; (i+1)*1024 <= len(pcm); i++ {
		if pcmRMS(pcm[i*1024:(i+1)*1024]) < speechRMS {
			continue
		}
		if n := len(out); n > 0 && out[n-1].End == i*512 {
			out[n-1].End = (i + 1) * 512
		} else {
			out = append(out, ts{i * 512, (i + 1) * 512})
		}
	}
	shortest, _ := strconv.Atoi(fields["min_speech_duration_ms"])
	out = slices.DeleteFunc(out, func(t ts) bool { return (t.End-t.Start)*1000 < shortest*16000 })
	_ = json.NewEncoder(w).Encode(map[string]any{"sample_rate": 16000, "timestamps": out})
}

func waitAtTestGate(ctx context.Context, o Opts, event string, samples int) error {
	if o.GateURL == "" {
		return nil
	}
	request, err := http.NewRequestWithContext(ctx, http.MethodPost, o.GateURL, nil)
	if err != nil {
		return err
	}
	request.Header.Set("X-Omnitest-Event", event)
	request.Header.Set("X-Omnitest-Samples", strconv.Itoa(samples))
	response, err := http.DefaultClient.Do(request)
	if err != nil {
		return err
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusNoContent {
		return fmt.Errorf("test gate answered %d", response.StatusCode)
	}
	return nil
}

// vadStream answers each binary message of float32 samples with a
// probability: 0.9 when its last 512 samples are loud, else 0.05.
func vadStream(o Opts, w http.ResponseWriter, r *http.Request) {
	c, err := websocket.Accept(w, r, nil)
	if err != nil {
		return
	}
	defer c.CloseNow()
	ctx, cancel := context.WithCancel(r.Context())
	defer cancel()
	total := 0
	defer func() { record(o, Record{Event: "vad-stream", Host: r.Host, Samples: total}) }()
	for {
		_, b, err := c.Read(ctx)
		if err != nil {
			return
		}
		if o.Mode == ModeVADError && total > 8000 {
			return // the stream breaks after half a second
		}
		n := len(b) / 4
		total += n
		var sum float64
		k := min(n, 512)
		for i := n - k; i < n; i++ {
			v := float64(math.Float32frombits(binary.LittleEndian.Uint32(b[i*4:])))
			sum += v * v
		}
		p := 0.05
		if k > 0 && math.Sqrt(sum/float64(k)) >= speechRMS {
			p = 0.9
		}
		_ = c.Write(ctx, websocket.MessageText, []byte(fmt.Sprintf(`{"probability":%g}`, p)))
	}
}

// diarizationStream answers each feed as the native Sortformer server does:
// ceil((1 + n/160) / 8) frames of four speakers' probabilities, the first
// speaker's 0.95 when the feed is speech, and the stream's state.
func diarizationStream(o Opts, w http.ResponseWriter, r *http.Request) {
	c, err := websocket.Accept(w, r, nil)
	if err != nil {
		return
	}
	defer c.CloseNow()
	c.SetReadLimit(-1)
	ctx := r.Context()
	total, processed := 0, 0
	defer func() { record(o, Record{Event: "diarization-stream", Host: r.Host, Samples: total}) }()
	for {
		_, b, err := c.Read(ctx)
		if err != nil {
			return
		}
		n := len(b) / 4
		total += n
		var sum float64
		for i := range n {
			v := float64(math.Float32frombits(binary.LittleEndian.Uint32(b[i*4:])))
			sum += v * v
		}
		first := 0.02
		if n > 0 && math.Sqrt(sum/float64(n)) >= speechRMS {
			first = 0.95
		}
		frames := (1 + n/160 + 7) / 8
		processed += frames
		rows := make([][]float64, frames)
		for i := range rows {
			rows[i] = []float64{first, 0.01, 0.01, 0.01}
		}
		reply, _ := json.Marshal(map[string]any{"frames": frames, "speakers": 4, "probabilities": rows, "segments": []any{},
			"state": map[string]int{"fifo_length": min(processed, 188), "spkcache_length": 0, "frames_processed": processed}})
		_ = c.Write(ctx, websocket.MessageText, reply)
	}
}
