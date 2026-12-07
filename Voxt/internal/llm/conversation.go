package llm

// InConversation is own, a request (its system prompt, then its user
// messages), as the next message of one conversation: note closes the
// system prompt (none when empty), then come the turns before it, then
// own's last message. A dictation's clean-up and a meeting's correction
// both ask their pieces this way (behavior.md 5.31c); the system prompt
// is the same in every request, so a service's prompt cache keeps the
// turns before. It carries the Recent turns.
func InConversation(own []Message, note string, turns []Message) []Message {
	turns = Recent(turns)
	last := len(own) - 1
	system := own[0]
	if note != "" {
		system.Content += "\n\n" + note
	}
	msgs := make([]Message, 0, len(own)+len(turns))
	msgs = append(msgs, system)
	msgs = append(msgs, own[1:last]...)
	msgs = append(msgs, turns...)
	return append(msgs, own[last])
}

// MaxTurns is how many earlier turns (a user message and the model's
// answer) a request carries at most, so that the conversation of a long
// recording or meeting stays within the model's context.
const MaxTurns = 24

// Recent is the newest of turns a request carries: all of them up to
// MaxTurns, then the oldest dropped MaxTurns/2 at a time, so that the
// turns a request starts with stay the same, and cached, for the next
// MaxTurns/2 requests.
func Recent(turns []Message) []Message {
	pairs, half := len(turns)/2, MaxTurns/2
	if pairs <= MaxTurns {
		return turns
	}
	return turns[(pairs-MaxTurns+half-1)/half*half*2:]
}
