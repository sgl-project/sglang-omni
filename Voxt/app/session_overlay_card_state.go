package main

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/dict"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

const (
	sessionCardBody          = "body"
	sessionCardProblem       = "problem"
	sessionCardProblemMore   = "problem-more"
	sessionCardSource        = "source"
	sessionCardBubble        = "bubble"
	sessionCardLiveAnswerKey = "live-answer"
)

// sessionCardViewState is the JSON-safe display state of one answer card.
type sessionCardViewState struct {
	ID    string `json:"id"`
	Kind  string `json:"kind"`
	Title string `json:"title"`
	// Sessions is the card's session row (overlay_session_row.go, #4005);
	// none with sessions off. Empty: the session has no card yet.
	Sessions          []sessionChipViewState `json:"sessions,omitempty"`
	Empty             bool                   `json:"empty,omitempty"`
	Message           string                 `json:"message,omitempty"`
	NoticeAction      string                 `json:"notice_action,omitempty"`
	NoticeActionLabel string                 `json:"notice_action_label,omitempty"`
	Why               string                 `json:"why,omitempty"`
	TargetName        string                 `json:"target_name,omitempty"`
	Language          string                 `json:"language,omitempty"`
	LanguageLabel     string                 `json:"language_label,omitempty"`
	Thinking          sessionThinkingValue   `json:"thinking"`
	ThinkingLabel     string                 `json:"thinking_label,omitempty"`
	FollowTooltip     string                 `json:"follow_tooltip,omitempty"`
	Replace           bool                   `json:"replace,omitempty"` // Insert replaces the selection: its label says so
	// ReadOnly: the selection takes no text (a page, a PDF); Copy is the
	// card's only way out, and Return copies.
	ReadOnly    bool   `json:"read_only,omitempty"`
	CopyTooltip string `json:"copy_tooltip,omitempty"`
	// MainKey is the key cap after the main button (Insert, Replace, Copy
	// over a read-only selection: the card's r), CloseKey the one before
	// Close (the cancel shortcut, while nothing streams); "" for none.
	MainKey        string             `json:"main_key,omitempty"`
	CloseKey       string             `json:"close_key,omitempty"`
	Attachment     string             `json:"attachment,omitempty"`
	ThumbnailCount int                `json:"thumbnail_count,omitempty"`
	InputCount     int                `json:"input_count,omitempty"`
	Inputs         []sessionCardInput `json:"inputs,omitempty"`
	ProblemCode    string             `json:"problem_code,omitempty"`
	SizeStep       int                `json:"size_step"`
	// Long: the result opens as a sheet of paper (longResult), over it what
	// it was translated from: SourceLine names it, SourceOpen shows Source.
	Long          bool                  `json:"long,omitempty"`
	Source        string                `json:"source,omitempty"`
	SourceLine    string                `json:"source_line,omitempty"`
	SourceLines   int                   `json:"source_lines,omitempty"`
	SourceOpen    bool                  `json:"source_open,omitempty"`
	Frame         settings.CardFrame    `json:"frame,omitzero"` // the size the user dragged it to
	Levels        [session.Bars]float64 `json:"levels"`
	Blocks        []sessionCardBlock    `json:"blocks"`
	Live          [2]sessionCardBlock   `json:"live"`
	LiveCount     int                   `json:"live_count"`
	Busy          bool                  `json:"busy"`
	Recording     bool                  `json:"recording"`
	Writing       bool                  `json:"writing"`
	Conversation  bool                  `json:"conversation"`
	Failed        bool                  `json:"failed"`
	Copied        bool                  `json:"copied"`
	Heard         bool                  `json:"heard"`
	CanInsert     bool                  `json:"can_insert"`
	CanCopy       bool                  `json:"can_copy"`
	CanFollowUp   bool                  `json:"can_follow_up"`
	CanStop       bool                  `json:"can_stop"`
	CanStopAnswer bool                  `json:"can_stop_answer"`
	// CanUseTranscript: Transcribe's clean-up or Translate's speech can go in as recognised instead (#3821).
	CanUseTranscript bool `json:"can_use_transcript,omitempty"`
	CanRetry         bool `json:"can_retry"`
	// CanTask: what was asked can go to DeepSeek Harness as a task (the
	// Tasks page), to be done and not only answered.
	CanTask      bool `json:"can_task,omitempty"`
	CanLanguage  bool `json:"can_language"`
	ShowThinking bool `json:"show_thinking"`
	CanThink     bool `json:"can_think"`
}

// sessionCardInput is the JSON-safe form of one original sent with the answer.
type sessionCardInput struct {
	Label  string `json:"label"`
	Text   string `json:"text,omitempty"`
	Chars  int    `json:"chars,omitempty"`
	Lines  int    `json:"lines,omitempty"`
	Width  int    `json:"width,omitempty"`
	Height int    `json:"height,omitempty"`
	Image  bool   `json:"image,omitempty"`
}

// sessionCardBlock is one laid-out body, failure, source, or conversation block.
type sessionCardBlock struct {
	Key        string `json:"key"`
	Kind       string `json:"kind"`
	Turn       int    `json:"turn"`
	Title      string `json:"title,omitempty"`
	Text       string `json:"text"`
	Quote      string `json:"quote,omitempty"`
	FullQuote  string `json:"full_quote,omitempty"`
	Live       bool   `json:"live,omitempty"`
	User       bool   `json:"user,omitempty"`
	Selectable bool   `json:"selectable"`
	Cut        bool   `json:"cut,omitempty"`
	Open       bool   `json:"open,omitempty"`
	// Preview: a live user side still shows the streaming speech
	// model's words, drawn dim until the recognised text replaces them.
	Preview bool `json:"preview,omitempty"`
	// Markdown: the text renders as Markdown (a Rewrite's answer, #4119);
	// a live one is still being written, its half-written syntax healed.
	Markdown bool `json:"markdown,omitempty"`
	// Highlights are the dictionary words' byte ranges in Text (#4055).
	Highlights []textHighlight `json:"highlights,omitempty"`
	// Images: the pictures a user side sent, as indices into the card's
	// input previews (the Rewrite card draws them over the bubble).
	Images []int `json:"images,omitempty"`
	// Long is the card's, for its answers.
	Long bool `json:"-"`
}

// sessionCardProjectionInput contains the domain inputs used by the pure card builder.
type sessionCardProjectionInput struct {
	Snapshot          session.Snapshot
	Answer            answerCard
	Sessions          []sessionChipViewState
	Empty             bool
	KeepsHistory      bool
	Own               bool
	Writing           bool
	HideLiveText      bool
	ShownDraft        string
	FollowKeys        string
	CanFollowUp       bool
	Tasks             bool // DeepSeek Harness is there for a task
	CopyKey           bool
	InsertKey         bool
	CancelKey         string // the cancel shortcut's name, "" when it is not bound
	ThinkingProvider  settings.Provider
	Generation        settings.Generation
	SizeStep          int
	Frame             settings.CardFrame
	BoxSessionID      string
	BoxThumbnailCount int
	// Chat lays a single answer out as a chat turn: the Rewrite card.
	Chat bool
	// LivePreviews are the pictures the live follow-up sends, after the card's.
	LivePreviews []answerInputPreview
	// Reveal is the part of the ended answer shown while it streams on.
	Reveal string
}

func buildSessionCardViewState(translator *i18n.Translator, input sessionCardProjectionInput) sessionCardViewState {
	snapshot, card := input.Snapshot, input.Answer
	if input.HideLiveText {
		snapshot.Partial, snapshot.Draft = "", ""
	}
	if !card.open {
		state := sessionCardViewState{SizeStep: input.SizeStep, Frame: input.Frame, Sessions: input.Sessions}
		if input.Writing || input.Chat {
			state.ID, state.Kind = snapshot.ID, string(snapshot.Kind)
			state.Title = sessionCardTitleFor(translator, snapshot.Kind, snapshot.Title)
			state.TargetName = snapshot.Target.Name
			state.Language = snapshot.TargetLanguage
			state.LanguageLabel = compose.LanguageName(snapshot.TargetLanguage, translator.Locale())
			state.Busy, state.Writing, state.CanStopAnswer = true, true, snapshot.CanStop()
			state.CanUseTranscript = snapshot.CanSkip
			state.Attachment, state.ThumbnailCount = sessionCardAttachment(input)
			state.Conversation = input.Chat
			state.Live, state.LiveCount = buildSessionCardLiveTail(input, true)
		} else if input.Empty {
			// A session without a card: the session row and what to do next.
			hint := translator.T("Nothing here yet. Start a Rewrite, Translate or Transcribe and it runs in this session.")
			if !input.KeepsHistory {
				hint += " " + translator.T("History is off, so sessions end when Voxt quits.")
			}
			state.Empty, state.Title = true, translator.T("New session")
			state.Blocks = []sessionCardBlock{{Key: "empty", Kind: sessionCardBody, Text: hint}}
		}
		return state
	}

	redo := input.Own && snapshot.ID == card.redo
	follow := input.Own && !redo
	lang, think := card.lang, card.think
	if redo {
		lang, think = card.redoLang, card.redoThink
	}
	state := sessionCardViewState{
		ID: card.id, Kind: string(card.kind), Title: sessionCardTitleFor(translator, card.kind, card.title),
		Sessions: input.Sessions,
		Message:  card.msg, Why: card.why, TargetName: card.target.Name,
		Language: lang, LanguageLabel: compose.LanguageName(lang, translator.Locale()),
		Thinking: sessionThinkingValueOf(think), SizeStep: input.SizeStep, Frame: input.Frame,
		Busy: input.Own, Conversation: card.conversation || follow || input.Chat, Failed: card.problem != nil,
		Copied: card.copied, CanCopy: card.text != "",
		CanInsert:   card.problem == nil && card.text != "" && !input.Own,
		Replace:     card.replace,
		ReadOnly:    card.readOnly,
		CanLanguage: card.kind == store.KindTranslate && card.problem == nil && !snapshot.State.Live(),
		CanFollowUp: input.CanFollowUp, CanStop: follow && snapshot.State == session.Recording,
		CanStopAnswer: follow && snapshot.CanStop(), CanRetry: card.problem != nil && !snapshot.State.Live(),
		FollowTooltip: continueTipFor(translator, input.FollowKeys),
		CanTask: input.Tasks && card.kind == store.KindRewrite && card.problem == nil && !input.Own &&
			strings.TrimSpace(card.input.Raw) != "" && !snapshot.State.Live(),
	}
	state.Attachment, state.ThumbnailCount = sessionCardAttachment(input)
	state.Inputs = sessionCardInputs(card.previews)
	inputKinds := 0
	if card.input.Selection != "" {
		inputKinds++
	}
	if card.input.Typed != "" {
		inputKinds++
	}
	if state.Attachment != "" {
		inputKinds++
	}
	if inputKinds > 1 {
		state.InputCount = len(state.Inputs)
	}
	if sessionCardRedoWriting(input) {
		// The answer asked again streams in over the card's; a failure or a
		// cancel brings the card's back (endRedo).
		state.Title = sessionCardTitleFor(translator, card.kind, snapshot.Title)
		state.Writing, state.CanCopy = true, false
	}
	if card.problem != nil {
		state.ProblemCode = card.problem.Code
	}
	thinkingLevels := thinkLevels(input.ThinkingProvider)
	state.ShowThinking = card.problem == nil && !card.conversation && !follow && len(card.turns) <= 1 && len(thinkingLevels) > 1
	state.CanThink = state.ShowThinking && !snapshot.State.Live()
	if !snapshot.State.Live() {
		state.CloseKey = input.CancelKey
	}
	if state.ShowThinking {
		state.ThinkingLabel = thinkButtonTextFor(translator, think, input.Generation)
	}
	if !state.Failed {
		state.CopyTooltip = translator.T("Copy")
		if input.CopyKey {
			state.CopyTooltip = withKeys(state.CopyTooltip, "C")
		}
		if input.InsertKey {
			state.MainKey = "↵"
		}
		if card.readOnly && input.CopyKey {
			state.MainKey = "C"
		}
	}
	if state.Failed && !state.Conversation {
		state.Blocks = sessionCardFailureBlocks(translator, card)
	} else if !state.Conversation && !state.Writing {
		state.Blocks = []sessionCardBlock{sessionCardBodyBlock(card)}
	} else if input.Answer.kind != store.KindRewrite || !sessionCardRedoWriting(input) {
		state.Blocks = sessionCardConversationBlocks(card, input.Chat)
		state.Recording = follow && snapshot.State == session.Recording
		state.Heard = !snapshot.HeardAt.IsZero()
		copySessionLevels(&state.Levels, snapshot.Levels)
	}
	if last := len(state.Blocks) - 1; input.Reveal != "" && last >= 0 && !state.Blocks[last].User {
		// The text shown so far keeps the block's Selectable: it can be
		// selected and copied while the rest is still paced in (#4151).
		state.Blocks[last].Text, state.Blocks[last].Live = strings.TrimSpace(input.Reveal), true
	}
	state.Live, state.LiveCount = buildSessionCardLiveTail(input, follow)
	if state.Conversation && card.problem != nil && state.Message == "" {
		state.Message, _, _ = sessionProblemTextFor(translator, card.problem)
	}
	return state
}

// sessionCardBodyBlock is an ended card's text, its dictionary words'
// spans moved to the trimmed text.
func sessionCardBodyBlock(card answerCard) sessionCardBlock {
	text := strings.TrimSpace(card.text)
	block := sessionCardBlock{Key: "answer", Kind: sessionCardBody, Text: text, Selectable: text != "",
		Markdown: card.kind == store.KindRewrite && text != ""}
	offset := strings.Index(card.text, text)
	for _, span := range card.highlights {
		block.Highlights = append(block.Highlights, textHighlight{Start: span.Start - offset, End: span.End - offset})
	}
	return block
}

func sessionCardTitleFor(translator *i18n.Translator, kind store.Kind, title string) string {
	if title = strings.TrimSpace(title); title != "" {
		return title
	}
	switch kind {
	case store.KindTranslate:
		return translator.T("Translation")
	case store.KindRewrite:
		return translator.T("Rewrite") // the input card's title: one card from the shortcut to the answer
	}
	return translator.T("Transcription")
}

func sessionCardFailureBlocks(translator *i18n.Translator, card answerCard) []sessionCardBlock {
	text, more, _ := sessionProblemTextFor(translator, card.problem)
	blocks := []sessionCardBlock{{Key: "problem", Kind: sessionCardProblem, Text: text, Selectable: false}}
	if more != "" {
		blocks = append(blocks, sessionCardBlock{Key: "problem-more", Kind: sessionCardProblemMore, Text: more, Selectable: true})
	}
	input := card.input
	if card.kind == store.KindRewrite && input.Raw != "" && input.Selection != "" {
		blocks = append(blocks, sessionCardBlock{Key: "source-0", Kind: sessionCardSource, Text: strings.TrimSpace(input.Raw), Selectable: true})
	}
	if source := cmpOr(input.Selection, input.Raw); source != "" {
		blocks = append(blocks, sessionCardBlock{Key: "source-last", Kind: sessionCardSource, Text: strings.TrimSpace(source), Selectable: true})
	}
	return blocks
}

// sessionCardRedoWriting says whether an answer asked again (another
// language or thinking level) is streaming over an open card's text.
func sessionCardRedoWriting(input sessionCardProjectionInput) bool {
	snapshot, card := input.Snapshot, input.Answer
	return card.open && !card.conversation && !input.HideLiveText && input.Own && snapshot.ID == card.redo &&
		snapshot.State == session.Composing && strings.TrimSpace(snapshot.Draft) != ""
}

func sessionCardWritingBlock(text string, kind store.Kind) sessionCardBlock {
	text = strings.TrimSpace(text)
	return sessionCardBlock{Key: sessionCardLiveAnswerKey, Kind: sessionCardBody, Text: text, Live: true, Selectable: text != "",
		Markdown: kind == store.KindRewrite && text != ""}
}

// sessionCardAnswerBlock is an answer: its text alone (the title the model
// gives it names it in History and the session row).
func sessionCardAnswerBlock(key, text string, live bool) sessionCardBlock {
	text = strings.TrimSpace(text)
	if text == "" {
		text = "…"
	}
	return sessionCardBlock{Key: key, Kind: sessionCardBubble, Text: text, Live: live, Selectable: !live, Markdown: true}
}

func sessionCardTurnKey(turn int, side string) string {
	return "turn-" + strconv.Itoa(turn) + "-" + side
}

// quoteMax is how much of a follow-up's selection its bubble shows before Show all.
const quoteMax, quoteLines = 160, 3

func quoteText(selection string, open bool) (string, bool) {
	selection = strings.TrimSpace(selection)
	short := selection
	if lines := strings.SplitN(short, "\n", quoteLines+1); len(lines) > quoteLines {
		short = strings.Join(lines[:quoteLines], "\n")
	}
	if runes := []rune(short); len(runes) > quoteMax {
		short = string(runes[:quoteMax])
	}
	if short == selection {
		return selection, false
	}
	if open {
		return selection, true
	}
	return strings.TrimSpace(short) + "…", true
}

func continueTipFor(translator *i18n.Translator, keys string) string {
	return withKeys(translator.T("Ask about this"), keys)
}

func updateSessionCardLiveState(translator *i18n.Translator, card *sessionCardViewState, input sessionCardProjectionInput) {
	card.Attachment, card.ThumbnailCount = sessionCardAttachment(input)
	follow := input.Own && input.Snapshot.ID != input.Answer.redo
	card.Recording = follow && input.Snapshot.State == session.Recording
	card.CanStop = follow && input.Snapshot.State == session.Recording
	card.CanStopAnswer = follow && input.Snapshot.CanStop()
	if input.Answer.kind == store.KindRewrite && sessionCardRedoWriting(input) {
		card.Title = sessionCardTitleFor(translator, input.Answer.kind, input.Snapshot.Title)
	}
	if !input.Answer.open && input.Writing {
		card.Title = sessionCardTitleFor(translator, input.Snapshot.Kind, input.Snapshot.Title)
		card.TargetName = input.Snapshot.Target.Name
		card.CanStopAnswer = input.Snapshot.CanStop()
		card.CanUseTranscript = input.Snapshot.CanSkip
	}
	card.Live, card.LiveCount = buildSessionCardLiveTail(input, follow)
}

type sessionCardProjectionKey struct {
	sessionID, answerID, kind, state      string
	answerText, title, message, why       string
	target, language, redo, redoLanguage  string
	providerID, providerModel             string
	thinking, redoThinking                sessionThinkingValue
	generationThinking, generationEffort  string
	generationBudget, sizeStep, turnCount int
	followKeys                            string
	frame                                 settings.CardFrame
	own, writing, hideLiveText, chat      bool
	reveal                                string
	canFollowUp, copied, conversation     bool
	copyKey, insertKey                    bool
	sessions                              string
	empty, keepsHistory                   bool
	redoWriting                           bool
	problemCode, attachment               string
	thumbnailCount, inputCount            int
	// highlights is the card's dictionary spans by identity: they are
	// set with the text, or after it (openAnswer).
	highlights *dict.Span
}

type sessionCardLiveProjectionKey struct {
	sessionID, state, raw, partial string
	selection, title, shownDraft   string
	target                         string
	own, writing, hideLiveText     bool
	canStop, canSkip               bool
}

func sessionCardKeyFor(input sessionCardProjectionInput) sessionCardProjectionKey {
	card, snapshot := input.Answer, input.Snapshot
	problemCode := ""
	if card.problem != nil {
		problemCode = card.problem.Code
	}
	var highlights *dict.Span
	if len(card.highlights) > 0 {
		highlights = &card.highlights[0]
	}
	attachment, thumbnailCount := sessionCardAttachment(input)
	return sessionCardProjectionKey{
		sessionID: snapshot.ID, answerID: card.id, kind: string(card.kind), state: string(snapshot.State),
		answerText: card.text, title: card.title, message: card.msg, why: card.why,
		target: card.target.Name, language: card.lang, redo: card.redo, redoLanguage: card.redoLang,
		providerID: input.ThinkingProvider.ID, providerModel: input.ThinkingProvider.Model,
		thinking: sessionThinkingValueOf(card.think), redoThinking: sessionThinkingValueOf(card.redoThink),
		generationThinking: input.Generation.Thinking, generationEffort: input.Generation.ThinkingEffort,
		generationBudget: input.Generation.ThinkingBudget, sizeStep: input.SizeStep, frame: input.Frame,
		turnCount: len(card.turns), followKeys: input.FollowKeys,
		own: input.Own, writing: input.Writing, hideLiveText: input.HideLiveText,
		canFollowUp: input.CanFollowUp, copied: card.copied, conversation: card.conversation, problemCode: problemCode,
		copyKey: input.CopyKey, insertKey: input.InsertKey,
		sessions: fmt.Sprint(input.Sessions), empty: input.Empty, keepsHistory: input.KeepsHistory,
		redoWriting: sessionCardRedoWriting(input), attachment: attachment, thumbnailCount: thumbnailCount, inputCount: len(card.previews) + len(input.LivePreviews), highlights: highlights, chat: input.Chat, reveal: input.Reveal,
	}
}

func sessionCardLiveKeyFor(input sessionCardProjectionInput) sessionCardLiveProjectionKey {
	snapshot := input.Snapshot
	return sessionCardLiveProjectionKey{sessionID: snapshot.ID, state: string(snapshot.State),
		raw: snapshot.Raw, partial: snapshot.Partial, selection: snapshot.Selection, title: snapshot.Title,
		target: snapshot.Target.Name, shownDraft: input.ShownDraft, own: input.Own, writing: input.Writing,
		hideLiveText: input.HideLiveText, canStop: snapshot.CanStop(), canSkip: snapshot.CanSkip}
}

func (a *app) sessionCardProjectionInput() sessionCardProjectionInput {
	snapshot := a.cardSnapshot()
	kind := a.answer.kind
	showSessions := !a.answer.temporary
	if !a.answer.open {
		kind = snapshot.Kind
		// An empty slot can still have the previous run's snapshot.
		showSessions = a.emptyCard || a.inSession(kind)
	}
	input := sessionCardProjectionInput{
		Snapshot: snapshot, Answer: a.answer, Empty: a.emptyCard, KeepsHistory: a.prefs.Privacy.KeepHistory,
		Own: a.cardSessionLive(), Writing: a.writingAnswer(),
		HideLiveText: a.prefs.Overlay.HideLiveText, ShownDraft: a.shownDraft(snapshot),
		SizeStep: a.prefs.Features.CardSize(string(kind)), Frame: a.cardFrame(string(kind)), BoxSessionID: a.boxSessionID(), BoxThumbnailCount: len(a.box.thumbs),
	}
	if showSessions {
		input.Sessions = a.taskSessionChips(false)
		a.inheritSessionWidth(&input, string(kind))
	}
	if !a.answer.open {
		input.Chat = a.boxWriting() // the first turn, sent, above its answer
		input.LivePreviews = a.boxLivePreviews(input)
		return input
	}
	if a.box.shown && a.boxAnswered() {
		// The Rewrite card is a chat from its first answer on (a
		// translation it follows up too): the instruction above the
		// answer, as every later turn shows.
		input.Chat = true
		input.LivePreviews = a.boxLivePreviews(input)
	}
	input.Reveal, _ = a.revealedAnswer()
	input.FollowKeys = a.featureTipKeys(hotkey.Rewrite)
	input.CanFollowUp = a.canFollowUp()
	input.Tasks = a.prefs.Features.TasksOn && a.tasks.found
	if a.hotkeyPlan().Cancel != nil {
		input.CancelKey = chordLabel(a.prefs.Features.Cancel.Keys)
	}
	for _, binding := range hotkey.ResultBindings(1, a.hotkeyPlan().Cancel, hotkey.CardCopy, hotkey.CardInsert, hotkey.CardRewrite) {
		action, _, _ := hotkey.CardAction(binding.ID)
		switch action {
		case hotkey.CardCopy:
			input.CopyKey = true
		case hotkey.CardInsert:
			input.InsertKey = true
		case hotkey.CardRewrite:
			if !input.Chat {
				input.FollowKeys = "R" // the card's own, while the pointer is on it
			}
		}
	}
	input.ThinkingProvider, _ = a.llmService(a.answer.llmID)
	input.Generation = a.llmGeneration(a.answer.llmID)
	if sessionCardRedoWriting(input) && input.Snapshot.ImageHint != "box" {
		input.Answer.attach = input.Snapshot.ImageHint
		input.Answer.previews = answerInputPreviews(input.Snapshot, nil)
		input.Answer.images, input.Answer.ui.thumbs = nil, nil
	}
	return input
}

func (a *app) refreshSessionCardProjection(projection *sessionOverlayProjection, next *sessionOverlayViewState) {
	input := a.sessionCardProjectionInput()
	a.ov.ui.cardThumbs = input.Answer.ui.thumbs
	a.ov.ui.cardPreviews = input.previews()
	if !input.Answer.open && a.sess.ID == a.boxSessionID() {
		a.ov.ui.cardThumbs = a.box.thumbs
	}
	key, liveKey := sessionCardKeyFor(input), sessionCardLiveKeyFor(input)
	if !projection.cardReady || key != projection.cardKey {
		projection.card = buildSessionCardViewState(projection.translator, input)
		projection.cardKey, projection.cardReady = key, true
	} else if liveKey != projection.cardLiveKey {
		updateSessionCardLiveState(projection.translator, &projection.card, input)
	}
	projection.cardLiveKey = liveKey
	snapshot := a.cardSnapshot()
	projection.card.Heard = !snapshot.HeardAt.IsZero()
	a.syncLongResult(&projection.card, input)
	copySessionLevels(&projection.card.Levels, snapshot.Levels)
	next.Card = &projection.card

}

func cmpOr(first, second string) string {
	if first != "" {
		return first
	}
	return second
}

// usesRecordingPreview says Translate or Rewrite keeps its transcription
// preview until the answer card opens. Selection is read after the shortcut,
// so the geometry must not depend on whether it has arrived yet.
func usesRecordingPreview(s session.Snapshot) bool {
	if s.Try || (s.Kind != store.KindTranslate && s.Kind != store.KindRewrite) {
		return false
	}
	return s.State.Live()
}

func (a *app) writingAnswer() bool {
	if a.bgVisible() {
		s := a.bgSess
		return s.State.Live() && s.Card && strings.TrimSpace(s.Draft) != ""
	}
	snapshot := a.pillSession()
	return !a.answer.open && snapshot.State == session.Composing && snapshot.Card && !snapshot.Try && strings.TrimSpace(snapshot.Draft) != ""
}

// featureTipKeys is feature's shortcut as tooltips write it, "" with none.
func (a *app) featureTipKeys(feature string) string {
	hotkeys := hotkey.HotkeysOf(a.prefs.Features, feature)
	if len(hotkeys) == 0 {
		return ""
	}
	return tipKeys(hotkeys[0].Keys)
}

func (a *app) featureKeys(feature string) string {
	hotkeys := hotkey.HotkeysOf(a.prefs.Features, feature)
	if len(hotkeys) == 0 {
		return ""
	}
	return uitext.HotkeyText(hotkeys[0].Keys)
}

// textHighlight is a dictionary word's byte range in a view's text (#4055),
// so views draw highlights without importing internal/dict.
type textHighlight = dict.Span
