// Package session is the one owner of a voice session: a state machine
// that takes a shortcut's press to a delivered result.
//
//	idle ─Start─▶ recording ─Stop─▶ recognizing ─▶ composing ─▶ delivering ─▶ done
//	                  │                  │             │             │
//	                  └──────────────────┴── Cancel ───┴─────────────┴──▶ cancelled
//	                  └──────────── an error with no way on ────────────▶ failed
//
// Translate starts in reading (the selection): with selected text it goes
// straight to composing, else it records. Rewrite reads the selection
// while it records: the spoken instruction rewrites it, or, with nothing
// selected, says what to write. A session started with its text (a retry
// from the answer card, another target language) starts in composing.
//
// Every session has an id; its callbacks (audio frames, the speech
// model's partials, timers) carry it, and anything that arrives for a
// session that is not the current one, or after it ended, is dropped. A
// session ends once: done, cancelled or failed, with one history entry
// (when the settings keep history).
//
// While it records, the PCM goes to a streaming speech model as it comes
// (partial text for the overlay), or is kept for a file transcriber,
// which gets it on Stop; either way the recording is kept in memory as
// the WAV a history entry may keep. After recognition one language-model
// request (internal/compose) cleans the text up, unless the feature has
// it off; if it fails or times out the raw text goes on. Then
// internal/deliver inserts it, or leaves it for the answer card.
//
// Everything platform is behind an interface: the microphone and the
// text I/O (the helper; helperio.go adapts the supervisor), the speech and
// language models (Resolver), the history and the dictionary (store),
// the clock. Tests drive the whole machine on Linux with fakes.
//
// Imports: appctx, asr, compose, core, deliver, dict, llm, settings, store,
// helper/proto, lang.
package session

import (
	"context"
	"errors"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/appctx"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/deliver"
	"github.com/sgl-project/sglang-omni/Voxt/internal/dict"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

// Kind is the feature of a session.
type Kind = store.Kind

// State is where a session is.
type State string

const (
	Idle State = "idle" // no session yet
	// Reading: Translate reads the selection before it records.
	Reading     State = "reading"
	Recording   State = "recording"
	Recognizing State = "recognizing"
	Composing   State = "composing"
	Delivering  State = "delivering"
	Done        State = "done"
	Cancelled   State = "cancelled"
	Failed      State = "failed"
)

// Live reports whether a session in state s has not ended.
func (s State) Live() bool {
	switch s {
	case Reading, Recording, Recognizing, Composing, Delivering:
		return true
	}
	return false
}

// Ended reports whether s is an end.
func (s State) Ended() bool { return s == Done || s == Cancelled || s == Failed }

// Problem codes.
const (
	// ProblemNoASR: no speech model is ready (Speech models).
	ProblemNoASR = "noASR"
	// ProblemSpeechWait: the speech model is still downloading
	// (StartRequest.SpeechWait, which Err says).
	ProblemSpeechWait = "speechWait"
	// ProblemMicrophone: macOS refused the microphone.
	ProblemMicrophone = "microphone"
	ProblemMicBusy    = "mic-busy"
	// ProblemDevice: no input gave audio.
	ProblemDevice = "device"
	// ProblemHelper: the helper is not running (or died).
	ProblemHelper = "helper"
	// ProblemASR: the speech model failed (Err is an *asr.Error). Degraded:
	// its Final failed, and the session went on with the text it had (the
	// live preview's, or the pieces it recognised while it recorded).
	ProblemASR = "asr"
	// ProblemLLM: the language model failed or timed out. Transcribe: the
	// raw text went on (Degraded); Translate and Rewrite: the answer card
	// shows the error, to try again.
	ProblemLLM = "llm"
	// ProblemNoSpeech: the recording is near silence. Nothing is kept of it.
	ProblemNoSpeech = "noSpeech"
	// ProblemMicMuted: the recording is digital silence, as from a muted
	// input. Nothing is kept.
	ProblemMicMuted = "micMuted"
	// ProblemNoWords: there was sound, and no words were found in it. The
	// history keeps the recording, for Retry.
	ProblemNoWords = "noWords"
	// ProblemTooShort: the recording was too short to send (the session
	// is cancelled quietly).
	ProblemTooShort = "tooShort"
	// ProblemVoiceprintRejected: the speaker did not match the enrolled owner voiceprint.
	ProblemVoiceprintRejected = "voiceprintRejected"
	// ProblemNoLLM: Translate and Rewrite need a language model, and none
	// is ready (Speech models).
	ProblemNoLLM = "noLLM"
	// ProblemEmpty: the language model answered nothing (Translate,
	// Rewrite).
	ProblemEmpty = "empty"
	// ProblemTruncated: the language model stopped at its length limit
	// (Translate, Rewrite; Degraded). The answer goes to the card, which
	// says it may be incomplete; nothing is inserted or replaced.
	ProblemTruncated = "truncated"
	// ProblemUnsupported: the feature does not work (an unknown kind).
	ProblemUnsupported = "unsupported"
	// ProblemInternal: anything else.
	ProblemInternal = "internal"
)

// ErrNotTranslated marks an answer that still looks untranslated after Translate's strict retry.
var ErrNotTranslated = errors.New("the language model did not translate the text")

// Problem is what went wrong in a session.
type Problem struct {
	Code string
	Err  error
	// Degraded: the session went on without the failed part.
	Degraded bool
}

// VoiceprintVerifier checks whether mono 16 kHz PCM16 audio matches the enrolled owner.
type VoiceprintVerifier interface {
	Verify(ctx context.Context, pcm []byte) (matched bool, score float64, err error)
}

// VoiceprintOutcome reports segment-level owner speech verification and optional filtering.
type VoiceprintOutcome struct {
	Matched         bool
	Filtered        bool
	PCM             []byte
	Score           float64
	BestScore       float64
	MinScore        float64
	KeptSegments    int
	DroppedSegments int
	KeptDuration    time.Duration
	DroppedDuration time.Duration
}

// VoiceprintFilter optionally removes non-owner speech segments from a recording
// instead of rejecting the entire utterance when another voice is mixed in.
type VoiceprintFilter interface {
	FilterOwner(ctx context.Context, pcm []byte) (VoiceprintOutcome, error)
}

// HeardNothing reports whether the session ended for want of words, not
// because something failed.
func (p *Problem) HeardNothing() bool {
	switch p.Code {
	case ProblemNoSpeech, ProblemMicMuted, ProblemNoWords:
		return true
	}
	return false
}

// Timings are a session's stage times. Sent is how much of the
// recording (Audio) the speech model got: less without the silence the
// local voice activity detection left out (0 when it got none, or
// before recognition).
type Timings struct {
	Audio, Sent, ASR, LLM, Deliver, Total time.Duration
}

// Bars is the number of level bars a snapshot keeps (the overlay's
// waveform).
const Bars = 16

// Snapshot is a session as the UI sees it: a copy, published at each
// change (Config.OnChange) with an increasing Rev.
type Snapshot struct {
	Rev  uint64
	ID   string
	Kind Kind
	// StartKind is the feature the shortcut started; Kind is the current
	// one, which Manager.Switch changes while the session records.
	StartKind Kind
	// Switchable: Manager.Switch may change Kind while the session
	// records or its speech is recognised (not a try, a note, a task, a
	// retry nor a follow-up).
	Switchable bool
	State      State
	// Try: started from a page's Try area, the result stays there.
	Try bool
	// Note: started by the note shortcut (StartRequest.Note); the result
	// went to Config.Notes, or to the card when saving it failed.
	Note bool
	// Task: started by the task shortcut (StartRequest.Task); Result is the
	// task's text, which the app keeps until the user sends it.
	Task bool
	// HoldBinding is the binding whose long press started the session
	// (its release stops it); "" for none.
	HoldBinding string
	// Target is the app in front when the shortcut was pressed.
	Target proto.App
	// StartedAt: the shortcut; CapturedAt: when the microphone began
	// delivering audio (including any initial digital silence, which still
	// counts toward MaxLen and UploadLen); HeardAt: the first real audio
	// (zero until then: the user's first words are not heard yet);
	// StoppedAt: Stop.
	StartedAt, CapturedAt, HeardAt, StoppedAt time.Time
	// MaxLen is the length a recording stops at (Audio.MaxSeconds; 0:
	// none); UploadLen how long a recording gets before it is past the
	// speech model's upload limit and goes in pieces (0: none applies).
	// The pill warns as either nears (#3840).
	MaxLen, UploadLen time.Duration
	// Levels are the last Bars input levels, 0–1, oldest first;
	// LevelCount how many the session has had, which tells a view the
	// new ones from the ones it has shown.
	Levels     []float64
	LevelCount int
	// Waiting is what the session still waits for, once it waited
	// longer than Config.WaitNote (wait.go): the microphone's first audio,
	// or the speech model, still starting. The pill says so.
	Waiting Wait
	// Device is the input that records, FellBack whether it was not the
	// first choice. Switched counts the times the input went away and
	// another took over (Device names it); the pill says so.
	Device   string
	FellBack bool
	Switched int
	// Partial is a streaming speech model's text so far; Raw the final
	// recognised text (Rewrite's spoken instruction); Result what is
	// delivered.
	Partial, Raw, Result string
	// Highlights are dictionary term and alias byte ranges in a
	// Transcribe Result.
	Highlights []dict.Span
	// Spoken is the recognised text as the language model gets it (the
	// dictionary's aliases replaced), from Composing on; "" when nothing
	// was said (a selection to translate).
	Spoken string
	// Polishing: Rewrite's spoken instruction goes through Transcribe's
	// clean-up first and Raw is still as heard (wall 162). PolishFailed:
	// that clean-up failed, so the instruction went as heard.
	Polishing, PolishFailed bool
	// Selection is the selected text read when the shortcut fired
	// (Translate, Rewrite; "" for none), SelectionVia how ("ax", "copy").
	Selection, SelectionVia string
	TaskField               string // The helper’s temporary destination for a task answer, even at a caret.
	// ReadingSelection: the selection is still being read from the app in
	// front, which may get a ⌘C, so VoxtNew must not come in front yet.
	ReadingSelection bool
	// Typed is Rewrite's typed text that went with the request (the
	// input box's; "" for none).
	Typed string
	// TargetLanguage is Translate's (a code: "en", "zh-Hans").
	TargetLanguage string
	// Draft is the answer so far while the language model writes
	// (Transcribe's clean-up, Translate, Rewrite); Title the answer's
	// title (Rewrite writing from scratch).
	Draft, Title string
	// Retried: Translate asked again, strictly (the first answer looked
	// untranslated).
	Retried bool
	// CanSkip: while Composing, SkipLLM inserts the recognised text in
	// place of the model's answer (Transcribe, and Translate of speech).
	CanSkip bool
	// Thinking is the thinking level chosen in the preview while the
	// language model works (Manager.Rethink); nil: the service's setting.
	Thinking *llm.Thinking
	// Inserted: the result was pasted; Card: it shows in the answer card
	// (Delivery says why it was not inserted). While the model writes,
	// Card says the answer streams into the card.
	// Pasting: Delivering found a place that takes text.
	Inserted bool
	Card     bool
	Pasting  bool
	Delivery deliver.Reason
	// Replace: the card's result goes over the text selected in an
	// editable field when the session started (its Insert says Replace);
	// Over is that text when it was read, for the card's quote.
	// OverAt is where that selection was in the field (nil: unknown):
	// Replace checks it is still there. ReadOnly: text was selected where
	// none can be typed (a page): the card's main action is Copy.
	// Selected: text was selected where the session started, as its
	// start read found while it records (Over its text, when read): the
	// pill quotes it.
	Selected bool
	Replace  bool
	Over     string
	OverAt   *proto.TextRange
	ReadOnly bool
	// ImageHint says which picture went to the language model
	// ("window", "clipboard", "box"; "" for none), so the answer card
	// can say so.
	ImageHint string
	// ImagePreview is the immutable clipboard/window JPEG available for
	// display, with ImagePreviewKind identifying its source. It is preview-only:
	// ImageHint remains the record of what the request actually sent.
	ImagePreview     []byte
	ImagePreviewKind string
	// Landing says where the result was pasted (nil: not inserted): the
	// app, Target or the app the user went to and focused a text field
	// in. Target stays the app the scene was chosen for (the history's app).
	Landing *deliver.Landing
	// Scene is the app enhancement group the session falls in (scene.go);
	// nil until it is decided.
	Scene *appctx.Match
	// Profile is the composition's ("transcribe:cleanup+structure").
	Profile  string
	ASR, LLM Model
	Timings  Timings
	// DSP is the sound processing the speech model's copy went through
	// ("highpass+level"; "" for none), GainDB the gain it gave the speech
	// (a stream: at its end), to 0.1 dB.
	DSP     string
	GainDB  float64
	Problem *Problem
	// Recording: the session's history entry keeps its recording (the
	// settings', or for a while because recognition failed: Retry).
	Recording bool
}

// CanStop says whether StopLLM can end the answer streaming into the
// answer card where it is, keeping what the model wrote so far (#3886).
// Not Transcribe's clean-up: the rest of what was said would be lost
// (SkipLLM keeps all of it, as recognised).
func (s Snapshot) CanStop() bool {
	return s.Kind != store.KindTranscribe && s.State == Composing && s.Card && !s.Try && strings.TrimSpace(s.Draft) != ""
}

// Elapsed is how long the recording has run (from the first real audio),
// at now.
func (s Snapshot) Elapsed(now time.Time) time.Duration {
	if s.HeardAt.IsZero() {
		return 0
	}
	end := now
	if !s.StoppedAt.IsZero() {
		end = s.StoppedAt
	}
	if end.Before(s.HeardAt) {
		return 0
	}
	return end.Sub(s.HeardAt)
}

// CapturedElapsed is how long the microphone has been delivering audio
// (including any leading digital silence), at now. Capture counts leading
// silence toward MaxLen and UploadLen, so limit warnings use this instead
// of Elapsed. Falls back to HeardAt when CapturedAt is unset.
func (s Snapshot) CapturedElapsed(now time.Time) time.Duration {
	start := s.CapturedAt
	if start.IsZero() {
		start = s.HeardAt
	}
	if start.IsZero() {
		return 0
	}
	end := now
	if !s.StoppedAt.IsZero() {
		end = s.StoppedAt
	}
	if end.Before(start) {
		return 0
	}
	return end.Sub(start)
}

// Audio is the microphone: the helper's capture.start and capture.stop.
type Audio interface {
	// Record records as job id until Stop, the input's end or ctx's end
	// (which discards it), handing its events to fn in order, before it
	// returns.
	Record(ctx context.Context, id string, p proto.CaptureParams, fn func(AudioEvent)) (proto.CaptureResult, error)
	// Stop ends the recording id; Record returns before it does.
	Stop(ctx context.Context, id string) error
}

// AudioEvent is one notification of a recording: exactly one field set.
type AudioEvent struct {
	Started   *proto.CaptureStartedParams
	Level     *proto.LevelParams
	PCM       *proto.PCMParams
	Restarted *proto.RestartedParams
}

// LLM is a language model (an llm.Client over a local model).
type LLM interface {
	Chat(ctx context.Context, req llm.Request) (llm.Response, error)
}

// Services are the speech and language models of one session.
type Services struct {
	// ASR is nil when no speech model is ready (the session fails with
	// ProblemNoASR when it needs one).
	ASR     asr.Provider
	ASRInfo Model
	// LLM is nil when the feature has no language model ready.
	LLM     LLM
	LLMInfo Model
	// Fallback is Translate's fallback model, or with the Language models
	// page's switch another language model, asked when LLM fails; nil:
	// none.
	Fallback     LLM
	FallbackInfo Model
	// NextFallback opens the model after Fallback, for when Fallback fails
	// too; a nil LLM: none is left, or ctx ended. nil: Fallback is the last.
	NextFallback func(ctx context.Context) (LLM, Model)
	// VAD is the voice activity model (Silero) that finds the speech in
	// the recording; nil: the energy detector of internal/vad does, as it
	// does when the model fails (vad_model.go).
	VAD vad.Model
}

// Resolver opens the models a session of kind uses with settings s; it
// may block (it may start a runtime). speech false: the session hears
// nothing (a selection to translate, a typed text), so no speech model
// is opened and ASR stays nil (#3838). A model that is not ready is nil
// in Services (an error wrapping ErrNoASR works too).
type Resolver func(ctx context.Context, kind Kind, s settings.Settings, speech bool) (Services, error)

// ErrNoASR: no speech model is ready.
var ErrNoASR = errors.New("session: no speech model is ready")

// ErrBusy: a session is live already.
var ErrBusy = errors.New("session: a session is running")

// Selector reads the selected text of the app in front (the helper's
// textio.selection).
type Selector interface {
	Selection(ctx context.Context, p proto.SelectionParams) (proto.SelectionResult, error)
}

// Defaults of Config's limits.
const (
	DefaultMinRecording   = 300 * time.Millisecond
	DefaultASRTimeout     = 60 * time.Second
	DefaultASRPerSecond   = time.Second
	DefaultAudioRetention = 7 * 24 * time.Hour
	DefaultLLMBase        = 15 * time.Second
	DefaultLLMStall       = 5 * time.Second
	DefaultLLMPerChar     = 100 * time.Millisecond
	DefaultLLMTimeout     = 20 * time.Second
	DefaultWriteTimeout   = 60 * time.Second
	// DefaultReadTimeout must cover Translate's worst selection read:
	// the settle (selectionSettleMS), the modifier wait
	// (selectionModifierWaitMS) and the copy wait (selectionCopyMS),
	// plus AX and IPC overhead (selectionOverheadMS) — 2 s.
	DefaultReadTimeout = 2 * time.Second
	// DefaultRewriteReadTimeout and rewriteCopyMS: a long selection's
	// read, and its ⌘C landing on the clipboard (the helper's default
	// 300 ms), in Rewrite and a task (#3644: long selections failed).
	DefaultRewriteReadTimeout = 6 * time.Second
	rewriteCopyMS             = 1500
	DefaultDeliverTimeout     = 5 * time.Second
	DefaultStopGrace          = 3 * time.Second
	DefaultWaitNote           = 400 * time.Millisecond
	DefaultEndWordPause       = time.Second // Voxt 1.x's silence after the end word
)

// aside reports whether the result goes elsewhere than where the cursor
// is: to the notes or the tasks.
func (q StartRequest) aside() bool { return q.Note || q.Task }

// StartRequest starts a session.
type StartRequest struct {
	Kind Kind
	// Target is the app in front (hotkey.event's front, else the last
	// app.activated).
	Target proto.App
	// SelectionSource is the app whose selection Rewrite reads when it
	// differs from Target, such as Continue in another app. Zero uses Target.
	SelectionSource proto.App
	// Selection is the selection when it is known already (made in the
	// answer card): none is read.
	Selection string
	// HoldBinding: a long press of this binding started it.
	HoldBinding string
	// Try: from a page's Try area; nothing is inserted and nothing kept
	// (and no selection is read).
	Try bool
	// Note: a Transcribe session whose result is saved as a note
	// (Config.Notes), not inserted; like a try, it keeps no history entry
	// (Voxt 1.x's note sessions).
	Note bool
	// Task: a Transcribe session whose result is a task's text
	// (Snapshot.Result), not inserted. Its history entry stays, so that
	// text not sent yet survives a quit.
	Task bool
	// SelectionWithoutCopy restricts a task to accessibility reads while a chat may have focus.
	SelectionWithoutCopy bool
	// At is when the shortcut fired (zero: now).
	At time.Time
	// Text starts Translate or Rewrite with its input, without recording
	// or reading the selection: a retry from the answer card, or the
	// same text into another language.
	Text *TextInput
	// Box marks a Rewrite session as the input box's: the box's typed
	// text and pictures come from Config.BoxInput when the answer is
	// asked for. The pictures are the user's own: they always go to the
	// language model (llm.Request.ImagesRequired), ahead of a copied
	// picture or the window's, which an empty box leaves to today's
	// rule. Images, when set, goes the same way without the box (a
	// follow-up or a new take on the card's answer).
	Box    bool
	Images [][]byte
	// Composer returns dictation to the Ask editor without pasting into another app.
	Composer bool
	// TargetLanguage overrides Translate's target ("": the settings').
	TargetLanguage string
	// Thinking overrides the language model's thinking for Translate's
	// and Rewrite's answer (the answer card's thinking menu); nil: the
	// service's setting.
	Thinking *llm.Thinking
	// Card keeps the answer in the answer card, never inserted: the
	// card's text into another language (Voxt's language menu replaces
	// the card's answer).
	Card bool
	// Previous are a Rewrite conversation's earlier turns: the session is
	// a follow-up to the answer card.
	Previous []compose.Turn
	// Conversation is the first session of the card's conversation this
	// one continues (store.Entry.Conversation); "": it begins one.
	Conversation string
	// Replaces is the card answer this session replaces with a redo;
	// "": it adds a turn instead.
	Replaces string
	// SpeechWait, when set, ends the session with these words instead of
	// recording: the speech model it should use is still downloading.
	// Translating a selection needs none and goes on.
	SpeechWait string
}

// TextInput is a session's input given at Start.
type TextInput struct {
	// Raw is what was said (Translate's speech, Rewrite's instruction).
	Raw string
	// Selection is the selected text ("" for none).
	Selection string
	// Typed is Rewrite's typed text ("" for none).
	Typed string
}

func (s Snapshot) clone() Snapshot {
	if s.Levels != nil {
		s.Levels = append([]float64(nil), s.Levels...)
	}
	if s.Highlights != nil {
		s.Highlights = append([]dict.Span(nil), s.Highlights...)
	}
	if s.Problem != nil {
		p := *s.Problem
		s.Problem = &p
	}
	if s.Scene != nil {
		m := cloneMatch(*s.Scene)
		s.Scene = &m
	}
	return s
}

// ProblemOf classifies an error of a session.
func ProblemOf(err error) *Problem {
	if err == nil {
		return nil
	}
	p := &Problem{Code: ProblemInternal, Err: err}
	var pe *proto.Error
	var ae *asr.Error
	switch {
	case errors.Is(err, ErrNoASR):
		p.Code = ProblemNoASR
	case errors.As(err, &pe):
		switch pe.Code {
		case proto.CodePermissionDenied:
			p.Code = ProblemMicrophone
		case proto.CodeDeviceUnavailable:
			p.Code = ProblemDevice
		case proto.CodeBusy:
			p.Code = ProblemMicBusy
		}
	case errors.As(err, &ae):
		p.Code = ProblemASR
	case isHelperErr(err):
		p.Code = ProblemHelper
	}
	return p
}
