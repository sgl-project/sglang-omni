package sglive

// MeetingCommand sends only the text reviewed locally, never the meeting's transcript.
func (r *Run) MeetingCommand(text string) {
	r.send(map[string]string{"meeting_command": text})
}
