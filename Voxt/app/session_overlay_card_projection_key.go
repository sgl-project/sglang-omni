package main

import (
	"fmt"

	"github.com/sgl-project/sglang-omni/Voxt/internal/dict"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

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
	polishing, polishResolved             bool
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
		polishing: card.polishing, polishResolved: card.polishResolved,
		canFollowUp: input.CanFollowUp, copied: card.copied, conversation: card.conversation, problemCode: problemCode,
		copyKey: input.CopyKey, insertKey: input.InsertKey,
		sessions: fmt.Sprint(input.Sessions), empty: input.Empty, keepsHistory: input.KeepsHistory,
		redoWriting: sessionCardRedoWriting(input), attachment: attachment, thumbnailCount: thumbnailCount, inputCount: len(card.previews) + len(input.LivePreviews), highlights: highlights, chat: input.Chat, reveal: input.Reveal,
	}
}
