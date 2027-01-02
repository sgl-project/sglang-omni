package meeting

import (
	"context"
	"errors"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/speaker"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

// Mode is how the user wants this meeting captured.
type Mode string

const (
	ModeMeeting   Mode = "meeting"
	ModeSubtitles Mode = "subtitles" // system audio only, as before captions; no longer offered
	ModeCaptions  Mode = "captions"  // the caption band: microphone and system audio
	ModeRecording Mode = "recording"
	ModeImport    Mode = "import" // one imported, speaker-labelled recording
)

// Source is a recording track within a meeting.
type Source string

const (
	SourceMic    Source = "mic"
	SourceSystem Source = "system"
)

// State is where a meeting is in its lifecycle.
type State string

const (
	StateIdle        State = "idle"
	StateStarting    State = "starting"
	StateRecording   State = "recording"
	StatePaused      State = "paused"
	StateAsking      State = "asking"
	StateFinishing   State = "finishing"
	StateDone        State = "done"
	StateDiscarded   State = "discarded"
	StateFailed      State = "failed"
	StateInterrupted State = "interrupted"
)

// Stage is a substage while finishing (transcription and summary, C1-2+).
type Stage string

const (
	StageSaving       Stage = "saving"
	StageTranscribing Stage = "transcribing"
	StageSummary      Stage = "summary"
)

// Utterance is one PCM chunk for file-mode meeting ASR (C1-2).
type Utterance struct {
	Start, End time.Duration
	PCM        []byte
}

// Segment is one sentence on the timeline (filled in C1-2).
type Segment struct {
	ID          string
	Source      Source
	Speaker     string
	Start, End  time.Duration
	Text        string
	Translation string
	Final       bool
	StoreIdx    int // sqlite meeting_segments.idx (-1 before persist)
	mtdChunk    int // MOSS restarts speaker numbering per request. Never persisted.
	// heardEarlier: speech for this line began this long before Start (the
	// rest of a phrase cut at punctuation). Only unsaid reads it. Never persisted.
	heardEarlier time.Duration
	mtdAudio     mtdWindow // Actual input, including overlap and padding.
	polished     bool      // A live correction already replaced Text; never persisted.
}

// Problem is a user-visible warning during a meeting.
type Problem struct {
	Key string
}

// Snapshot is the live view of the active meeting for UI and tests.
type Snapshot struct {
	ID       string
	Mode     Mode
	State    State
	Stage    Stage
	Progress float64
	Started  time.Time
	Elapsed  time.Duration
	// Since is when the meeting began finishing (StateFinishing).
	Since time.Time
	// Quiet is how long the meeting has recorded since a track last heard
	// someone speak, pauses not counted: 0 while someone speaks. Silero
	// decides when the live recognition has it; else the level against
	// the room's floor (quiet.go).
	Quiet time.Duration
	// Levels are each track's last session.Bars input levels as bar
	// heights (session.Level), oldest first: its waveform.
	Levels       map[Source][]float64
	Live         map[Source]string
	Speakers     map[string]string
	LiveSpeakers map[Source]string
	// StreamSpeakers: a merged stream gave LiveSpeakers with Live, so they are current.
	StreamSpeakers bool
	SpeakerFailed  bool // stop name polling even when a higher-priority warning is visible
	SpeakerAt      time.Duration
	// System audio covered by the current partial, on the same clock as SpeakerAt.
	LiveSystemStart time.Duration `json:"-"`
	LiveSystemEnd   time.Duration `json:"-"`
	Segments        []Segment
	Translate       string
	AutomaticTarget bool
	Presenting      bool
	Captions        []Caption
	CaptionMissed   bool
	// SpeechLang is the language hint of the last recognition stream opened ("": detected).
	SpeechLang string
	Problem    *Problem
	// Mistake: it asks (StateAsking) because it ended with hardly anything
	// heard, not because history is off (mistake.go).
	Mistake bool
}

// StartRequest names a new meeting.
type StartRequest struct {
	MicDevices    []string // preferred inputs, retained across pause and reconnect
	Mode          Mode
	Lang          string
	CaptionTarget string // empty keeps ordinary meeting translation manual
	CaptionMain   string
	// Context is the user's context for this meeting (store.Meeting.Context).
	Context string
}

// Config wires a Manager to capture, storage, and settings.
type Config struct {
	Mic, System session.Audio
	Store       store.Meetings
	Dir         string // parent of per-meeting folders (<data>/meetings)
	Settings    func() settings.Meeting
	// Others are the languages that also go into the main one when live
	// translation follows Translate's Automatic; nil: none.
	Others func() []string
	// LiveOnly reports whether an ending meeting keeps its live transcript
	// (Power-saving meeting mode setting). If true, the final pass skips
	// recognition; correction, summary and audio retention still run.
	// nil means false. Reprocess transcript ignores it.
	LiveOnly func() bool
	// Tuning is Settings → Experimental's meeting rows; nil: Voxt's values.
	Tuning func() settings.MeetingTuning
	// Clean is Settings → Experimental's dictation clean-up rows: the
	// correction cuts and asks its parts as a dictation does; nil: Voxt's values.
	Clean func() settings.CleanTuning
	// Log writes a line of the correction's timing, without text; nil: none.
	Log       func(msg string)
	Privacy   func() settings.Privacy
	Now       func() time.Time
	FreeSpace func(dir string) (int64, error)
	// SystemCaptureOK is false when the helper lacks capture.system (C1-5).
	SystemCaptureOK func() bool
	// ModelHold keeps local speech models loaded for the meeting (C1-2).
	ModelHold local.Holder
	// ASR resolves live recognition per track; nil keeps WAV-only capture (tests).
	ASR func(ctx context.Context, src Source) (TrackASR, error)
	// SpeakerModel identifies system-audio voices independently of ASR and
	// meeting-window visibility; nil disables live acoustic labels.
	SpeakerModel speaker.Model
	SpeakerReady func() bool
	// Diarizer resolves MOSS-Transcribe-Diarize for the system track's final
	// pass; a nil diarizer keeps the selected model's plain transcription.
	Diarizer func(ctx context.Context) (asr.Diarizer, error)
	// DiarizerReady says, without loading MOSS, whether Diarizer would
	// give a diarizer; nil means it would.
	DiarizerReady func() bool
	// VoiceModel is an independent, revocable opt-in for the MOSS final pass.
	// A nil function or result keeps the normal speaker anchors.
	VoiceModel func() *VoiceModel
	// VAD finds speech regions for the final pass; nil uses energy analysis.
	VAD vad.Model
	// Compress writes a kept recording's WAV as AAC at out once the meeting
	// is filed (compress.go); nil keeps the WAVs.
	Compress func(ctx context.Context, wav, out string) error
	// Decode decodes a compressed track to PCM16 mono and its rate, for
	// reprocessing; nil leaves compressed tracks unread.
	Decode func(path string) ([]byte, int, error)
	// Context is what the language model corrects a transcript with;
	// nil for none.
	Context func(ctx context.Context) TranscriptContext
	// SpeechSettings supplies the same prompt preferences as dictation.
	SpeechSettings func() (settings.Settings, string)
	// LLM opens the language model for summary and live translation.
	LLM func(ctx context.Context, id string) (SummaryChat, error)
	// LLMIsLocal says whether the language model id is served on this Mac
	// (a loopback address); nil means no model is local. A local model's
	// correction does not overlap the final pass: it would share the GPU
	// and memory with recognition (as live polish avoids, 5.31b).
	LLMIsLocal func(id string) bool
	// correctOverlap carries the first track's speculative correction
	// to CorrectTranscript; Start or runFinalize arms it.
	correctOverlap *correctionOverlap
	// livePieces carries the tracks recognised while the meeting recorded
	// to the final pass, which recognises only what follows; Start arms it.
	livePieces *livePieces
	// Automatic finalization preserves a live acoustic transcript instead
	// of replacing its identities with an untimed or four-speaker pass.
	preserveLiveSpeakers bool
	// keepLive: the meeting that just ended keeps its live transcript
	// (LiveOnly, or every recorded track's ASR is stream-only and live lines
	// exist): the final pass recognises nothing, only files it.
	keepLive bool
	// MainLanguage names the user's primary language for summary prompts;
	// "" writes them in the meeting's spoken language, else the transcript's.
	MainLanguage func() string
	// Warn records a failure no caller waits for (the correction after a
	// meeting); nil drops it.
	Warn func(msg string)
	// Updated reports that a meeting's stored transcript or summary
	// changed after it ended (the correction and summary that follow it);
	// nil reports nothing.
	Updated func(id string)
	// SummaryDraft shows the summary of meeting id while the model writes
	// it: the title and text so far, longer each call; nil shows nothing.
	SummaryDraft func(id string, draft Summary)
}

// ErrBusy means a meeting is already live.
var ErrBusy = errors.New("meeting: one is running already")

// ErrNoMeeting names a meeting id that is not loaded.
var ErrNoMeeting = errors.New("meeting: not found")

// StartError means a track failed to start; the meeting does not begin.
// The Guidance values identify which capture or model needs attention.
const (
	GuidanceModel  = "meeting.model.unavailable"
	GuidanceMic    = "meeting.mic.unavailable"
	GuidanceSystem = "meeting.system.unavailable"
)

type StartError struct {
	Source   Source
	Err      error
	Guidance string // i18n key for the overlay
}

func (e *StartError) Error() string {
	if e.Err != nil {
		return e.Err.Error()
	}
	return "meeting: could not start " + string(e.Source)
}

func (e *StartError) Unwrap() error { return e.Err }

// clock is cfg.Now, time.Now without it.
func (cfg Config) clock() func() time.Time {
	if cfg.Now == nil {
		return time.Now
	}
	return cfg.Now
}

// together is how many correction batches or summary windows a remote
// model is asked at once (settings.CleanTuning.PartsTogether, a
// dictation's parts), one for a model on this Mac (as dictation asks it,
// behavior.md 5.31b) or without Config.Tuning.
func (cfg Config) together() int {
	if cfg.Tuning == nil || cfg.LLMIsLocal != nil && cfg.LLMIsLocal(cfg.Settings().LLM) {
		return 1
	}
	return settings.Or(cfg.clean().PartsTogether, llm.PartsTogether)
}

// whileRecording says whether the meeting is recognised in pieces,
// corrected and summarised while it records, as a dictation is
// (settings.MeetingTuning.AfterStop off); not without Config.Tuning.
func (cfg Config) whileRecording() bool {
	return cfg.Tuning != nil && !cfg.tuning().AfterStop
}

// clean is cfg.Clean's value, zero without it.
func (cfg Config) clean() settings.CleanTuning {
	if cfg.Clean == nil {
		return settings.CleanTuning{}
	}
	return cfg.Clean()
}

// tuning is cfg.Tuning's value, zero without it.
func (cfg Config) tuning() settings.MeetingTuning {
	if cfg.Tuning == nil {
		return settings.MeetingTuning{}
	}
	return cfg.Tuning()
}
