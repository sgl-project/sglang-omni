// Package asr is the shape of VoxtNew's speech recognition, which the
// session uses: a speech model (a Provider) is a file transcriber that
// takes a finished recording, a streamer that recognises while the user
// speaks, or both. The local speech models are internal/local's (the
// Omni native MLX servers of sglang_omni_mlx/native, in internal/omni);
// the remote speech services' clients are this package's subpackages
// (openai, doubao, aliyun, gemini, mimo, muse), set up by internal/providers.
//
// Audio is what the helper records: 16-bit little-endian PCM, mono, at
// 16 kHz (SampleRate), sent in frames of about 100 ms. File transcribers
// get it as a WAV file (WAV builds one).
//
// Everything here is goroutine-safe and blocks: call it off the main
// thread. Errors are *Error values with a Kind (config, server, network,
// protocol, audio, cancelled…) that the UI maps to a message and a way
// forward; they never carry a key.
//
// A remote service's endpoint must be https:// or wss:// unless its host
// is loopback (CheckEndpoint), and its WebSockets go through the proxy of
// the client it was given (WSClient).
//
// Imports: core.
package asr

import (
	"context"
	"net/http"
	"time"
)

// SampleRate is the rate of the PCM VoxtNew records and sends, in Hz.
const SampleRate = 16000

// Caps is what a speech model can do.
type Caps struct {
	// Stream: it implements Streamer (partial text while recording);
	// File: FileTranscriber (the whole recording after it stops).
	Stream bool
	File   bool
	// Prompt: it takes a free-text prompt (context, spelling, style),
	// FileRequest.Prompt / StreamRequest.Prompt. Hints: it takes a list
	// of words to favour (hot words), the dictionary's terms.
	Prompt bool
	Hints  bool
	// MaxBytes bounds one upload (0: no bound known); MaxDuration a
	// recording (0: none known). A PCM recording over MaxBytes goes in
	// pieces (TranscribeInPieces); others fail with KindAudio before
	// anything is sent.
	MaxBytes    int64
	MaxDuration time.Duration
	// Start bounds a local model's start, which Open waits for (0: none
	// beyond the recognition limit).
	Start time.Duration
}

// Provider is what every speech model has.
type Provider interface {
	// Caps says what it can do.
	Caps() Caps
}

// FileRequest is one recording to transcribe.
type FileRequest struct {
	// Audio is the recording: a WAV file (Format "wav") or raw PCM16LE
	// mono at SampleRate Hz (Format "pcm"; the speech model wraps it).
	Audio      []byte
	Format     string
	SampleRate int // of "pcm"; 0: SampleRate
	// Lang is a language hint (a lang code, "zh", "en"); "" detects.
	Lang string
	// LanguageHints is an ordered list of expected language codes (e.g. ["zh", "en", "ja"])
	// for multilingual-capable providers such as Soniox. When set, Lang (if non-empty) is
	// kept first and duplicates are removed.
	LanguageHints []string
	// Hints are words to favour; Prompt is free text about the speech.
	// Speech models without Caps.Hints fold the hints into the prompt.
	Hints  []string
	Prompt string
	// MaxBytes, when over 0 and under the service's own upload limit,
	// caps each upload instead (Settings → Audio, #3840): a longer PCM
	// recording goes in smaller pieces (TranscribeInPieces).
	MaxBytes int
	// KeepSilence asks model-side silence gating (SpeechOnly) to pass the
	// recording whole when the user turned off Settings → Audio → Skip silence.
	KeepSilence bool
}

// SpeakerSegment is one timed part of a diarized transcription.
type SpeakerSegment struct {
	Start, End time.Duration
	Speaker    string
	Text       string
	Final      bool
}

// Usage is the optional charge and input breakdown returned by a transcription API.
type Usage struct {
	// Parts preserves per-upload charges when a long recording is split.
	Parts        []Usage  `json:"-"`
	Seconds      float64  `json:"seconds,omitempty"`
	Input        int      `json:"input_tokens,omitempty"`
	ReportedUSD  *float64 `json:"cost,omitempty"`
	InputDetails struct {
		Audio int `json:"audio_tokens"`
		Text  int `json:"text_tokens"`
	} `json:"input_token_details"`
	Output int `json:"output_tokens"`
}

// Result is a finished transcription.
type Result struct {
	Usage    Usage
	Text     string
	Lang     string        // as the speech model reported it, "" when it did not
	Duration time.Duration // of the audio, when the speech model reported it
	Model    string
	Latency  time.Duration // from the end of the audio to the final text
	Segments []SpeakerSegment
}

// Diarizer transcribes a recording with timestamps and speaker labels.
type Diarizer interface {
	Provider
	Diarize(ctx context.Context, req FileRequest) (Result, error)
}

// FileTranscriber transcribes a whole recording and returns its text.
type FileTranscriber interface {
	Provider
	Transcribe(ctx context.Context, req FileRequest) (Result, error)
}

// StreamRequest opens a stream.
type StreamRequest struct {
	SampleRate    int      // of the PCM Send gets; 0: SampleRate
	Lang          string   // a language hint, "" detects
	LanguageHints []string // ordered expected languages for multilingual providers (e.g. Soniox)
	Hints         []string
	Prompt        string
	// note (chenye): LatePartials requests advisory whole-text candidates while an authoritative Final runs.
	LatePartials bool
	// LiveResult asks for the live text as the result, without a second
	// pass over the whole recording at Finish, where the model makes one
	// (settings.Audio.LiveResult); the others ignore it.
	LiveResult bool
	// NoPauseFinal: the recording goes on after its pauses (a meeting), so a
	// result recognised ahead in each of them would be thrown away. A model
	// that recognises none ahead ignores it.
	NoPauseFinal bool
	// Speakers is a meeting's key: its streams go on numbering the same
	// speakers, so one opened after a pause does not start again at s1
	// (ane's stereo streams); the others ignore it.
	Speakers string
	// EarlyPieces asks for the first stretch (EventPiece) sooner than the
	// model's policy gives it: the session works on the stretches while the
	// recording goes on. A model that finalises none ignores it.
	EarlyPieces bool
	// KeepSilence asks model-side silence gating (SpeechOnly) to pass audio
	// whole when the user turned off Settings → Audio → Skip silence.
	KeepSilence bool
	// PieceTuning replaces the model's policy of the pieces it recognises
	// while the recording goes on (settings.ASRTuning); zero keeps the
	// model's. A model that finalises none ignores it.
	PieceTuning PieceTuning
	// EnableSpeakerDiarization requests live speaker labels from streaming
	// providers that support it (e.g. Soniox enable_speaker_diarization).
	EnableSpeakerDiarization bool
}

// PieceTuning: from what length a recording is recognised in pieces
// (After), cut in the longest pause of at least PauseMin between Min and
// Max into the audio not yet recognised, else at Max; Early* are the same
// for a stream with EarlyPieces. A zero field keeps the model's value.
type PieceTuning struct {
	After, Min, Max, EarlyAfter, EarlyMin, EarlyMax, PauseMin time.Duration
}

// Pieces is how a model cuts a long recording for recognition, with the
// user's PieceTuning applied: pieces of Min to Max, each ending in the
// middle of the longest pause of at least PauseMin, else at the quietest
// Window by Max (vad.PieceEnd).
type Pieces struct {
	Min, Max, PauseMin, Window time.Duration
}

// PieceCutter is a model that recognises a long recording in pieces;
// false for one that never cuts.
type PieceCutter interface {
	Pieces(PieceTuning) (Pieces, bool)
}

// Streamer opens recognition streams.
type Streamer interface {
	Provider
	// Open connects and starts a session; it returns once the speech
	// model accepted it (or failed: not installed, not started, the
	// connection…), so that a failure shows before the user has said
	// much.
	Open(ctx context.Context, req StreamRequest) (Stream, error)
}

// EarlyPiecesEnabler lets a live stream switch to the model's earlier
// incremental Final policy after Open, when the session's eligibility
// decision was not yet available. A stream returns false when the policy
// can no longer be changed safely or is unsupported.
type EarlyPiecesEnabler interface {
	EnableEarlyPieces() bool
}

// Stream is one recognition session.
//
// note (chenye): Send and Finish are called from one goroutine (the session's);
// Close may be called from any goroutine. Events delivers EventPartial while
// audio comes in, then optionally EventCandidate while an opted-in authoritative
// Final runs, followed by exactly one EventFinal or EventError, then closes. A
// stream that finalises stretches of the recording while it continues may
// deliver EventPiece before them. ctx of Open bounds the whole stream:
// cancelling it ends the stream with a KindCancelled Error.
type Stream interface {
	// Send sends PCM16LE mono audio at the request's sample rate, any
	// length (the stream frames it as its speech model wants). It may
	// block for as long as the connection does.
	Send(pcm []byte) error
	// Finish says there is no more audio; EventFinal follows.
	Finish() error
	// Close abandons the stream (no EventFinal), closes the connection and
	// then Events. Safe to call more than once and after the end.
	Close()
	Events() <-chan Event
}

// ChannelSetter is a stereo Stream told which channels carry audio (left:
// microphone, right: system audio), so it does not analyse the other.
type ChannelSetter interface {
	SetChannels(mic, system bool) error
}

// Salvager is a Stream that can give the text it has when its final
// result failed or took too long (its live preview's, or the parts of
// the recording it recognised already): what the session inserts
// rather than nothing. "" for none.
type Salvager interface {
	Salvage() string
}

// EventKind is what an Event says.
type EventKind uint8

const (
	// EventPartial: the text so far (the whole hypothesis, not a delta);
	// it may change until the final one.
	EventPartial EventKind = iota + 1
	// EventFinal: the whole final text. The last event.
	EventFinal
	// EventError: the stream failed (Err is an *Error). The last event.
	EventError
	// EventPiece: a stretch of the recording is final while the recording
	// continues. Text is the final text so far (the stretches joined, a
	// prefix of the EventFinal's text), as EventPartial's is the whole
	// hypothesis; Result.Duration is the audio that text covers, from
	// the stream's start. Never the last event.
	EventPiece
	// note (chenye): EventCandidate is a whole provisional transcript for opted-in speculative work, never authoritative speech.
	EventCandidate
)

func (k EventKind) String() string {
	switch k {
	case EventPartial:
		return "partial"
	case EventFinal:
		return "final"
	case EventError:
		return "error"
	case EventPiece:
		return "piece"
	case EventCandidate:
		return "candidate"
	}
	return "unknown"
}

// Event is one event of a Stream.
type Event struct {
	Kind EventKind
	// note (chenye): Text is the whole transcript for EventPartial, EventCandidate, EventFinal and EventPiece.
	Text string
	// Result is the final event's details (Text repeats there).
	Result Result
	Err    error // EventError
}

// Config is what every remote service's New takes: the user's setup of it
// (settings.Provider) with its key from the Keychain.
type Config struct {
	// Endpoint overrides the service's default URL ("": the default).
	Endpoint string
	// Model is the model (Doubao: the resource id); "": the default.
	Model string
	// Key is the API key (Doubao: the Access Token). AppID is Doubao's
	// App ID.
	Key   string
	AppID string
	// Stream selects live streaming (true) or whole-recording upload (false)
	// for services that support both. nil keeps the service's default route.
	Stream *bool
	// HTTPClient is the client requests go through, with the app's proxy
	// (nil: a direct one); WebSockets use its proxy (WSClient).
	HTTPClient *http.Client
}
