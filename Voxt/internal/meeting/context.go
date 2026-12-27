package meeting

// A meeting's own context (store.Meeting.Context): what the user wrote for
// this one meeting, before it or after. Recognition and correction get it
// after the global speech context.

import (
	"context"
	"strings"
)

// ownContext reads the meeting id's context from the store at each use, so
// an edit made during or after the meeting reaches the next request.
func (cfg Config) ownContext(ctx context.Context, id string) string {
	if id == "" || cfg.Store == nil {
		return ""
	}
	mt, _, _ := cfg.Store.Meeting(ctx, id) // unread: the meeting goes on with the global context
	return mt.Context
}

// ownContext is the request's context as the meeting's row keeps it.
func (req StartRequest) ownContext() string { return strings.TrimSpace(req.Context) }

// withContext adds the meeting's own context to the prompt of a speech
// model that takes one, after the global speech context.
func (ta TrackASR) withContext(own string) TrackASR {
	if own = strings.TrimSpace(own); own != "" && ta.Caps.Prompt {
		ta.Prompt = joinContext(ta.Prompt, own)
		ta.StreamReq.Prompt = joinContext(ta.StreamReq.Prompt, own)
	}
	return ta
}

// withContext adds the meeting's own context to what a correction is told
// the meeting is about, after the global speech context.
func (tc TranscriptContext) withContext(own string) TranscriptContext {
	if own = strings.TrimSpace(own); own != "" {
		tc.Speech = joinContext(tc.Speech, own)
	}
	return tc
}

func joinContext(global, own string) string {
	if strings.TrimSpace(global) == "" {
		return own
	}
	return global + "\n\n" + own
}
