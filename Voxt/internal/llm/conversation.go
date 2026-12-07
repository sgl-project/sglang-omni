package llm

// InConversation is own, a request (its system prompt, then its user
// messages), as the next message of one conversation: note closes the
// system prompt (none when empty), then come the turns before it, then
// own's last message. A dictation's clean-up and a meeting's correction
// both ask their pieces this way (behavior.md 5.31c); the system prompt
// is the same in every request, so a service's prompt cache keeps the
// turns before.
func InConversation(own []Message, note string, turns []Message) []Message {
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
